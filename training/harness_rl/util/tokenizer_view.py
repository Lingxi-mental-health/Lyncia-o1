"""Build an immutable HF model view with a verified Rust-readable tokenizer.

Weights/configs stay as links to the source. Never write into the model source.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


_MANIFEST = ".r17_tokenizer_manifest.json"
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "config.json",
)


def _source_manifest(source):
    return dict(
        version=1,
        source=str(source),
        files={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in _TOKENIZER_FILES
            if (source / name).is_file()
        },
    )


def _reference(source):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=True)


def _backend(reference):
    backend = getattr(reference, "backend_tokenizer", None) or getattr(
        reference, "_tokenizer", None
    )
    if backend is None:
        from transformers.convert_slow_tokenizer import convert_slow_tokenizer
        from tokenizers import AddedToken

        backend = convert_slow_tokenizer(reference)
        for index, token in sorted(reference.added_tokens_decoder.items()):
            added = AddedToken(
                str(token),
                single_word=token.single_word,
                lstrip=token.lstrip,
                rstrip=token.rstrip,
                normalized=token.normalized,
                special=token.special,
            )
            (backend.add_special_tokens if token.special else backend.add_tokens)([added])
            if backend.token_to_id(str(token)) != index:
                raise ValueError("Converted tokenizer changed an added token ID")
    return backend


def _verify(reference, backend):
    if reference.get_vocab() != backend.get_vocab():
        raise ValueError("Converted tokenizer vocabulary or token IDs differ")
    texts = [
        "你好，我最近压力很大。",
        "Hello  world!\n\t",
        " café naïve 😀 中文123",
        "<think>分析</think><emotion>焦虑</emotion>",
        "",
        "a\r\nb\u00a0c",
    ]
    texts += list(reference.all_special_tokens)
    texts += [f"左{token}right" for token in reference.all_special_tokens]
    for text in texts:
        for special in (False, True):
            expected = reference.encode(text, add_special_tokens=special)
            actual = backend.encode(text, add_special_tokens=special).ids
            if expected != actual:
                raise ValueError("Converted tokenizer encoding differs on parity probes")
            if reference.decode(
                expected, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ) != backend.decode(actual, skip_special_tokens=False):
                raise ValueError("Converted tokenizer decoding differs on parity probes")
    return len(texts)


def model_view(source: str | Path, cache: str | Path, *, write: bool = False) -> Path:
    """Validate in memory for --check; atomically publish only for launch.

    Multiple launch nodes may race to publish the same content-addressed view.
    A preexisting view must match the source manifest and tokenizer parity.
    """
    from tokenizers import Tokenizer

    source = Path(source).resolve(strict=True)
    if not source.is_dir():
        raise ValueError("Tokenizer source must be an HF model directory")
    reference = _reference(source)
    backend = _backend(reference)
    _verify(reference, backend)
    if (source / "tokenizer.json").is_file():
        _verify(reference, Tokenizer.from_file(str(source / "tokenizer.json")))
        return source
    cache = Path(cache).resolve()
    if cache == source or source in cache.parents:
        raise ValueError("Tokenizer view must not be written inside the model source")
    manifest = _source_manifest(source)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:24]
    target = cache / key
    if not write:
        return target
    cache.mkdir(parents=True, exist_ok=True)

    def verify_view():
        if target.is_symlink() or json.loads((target / _MANIFEST).read_text()) != manifest:
            raise ValueError("Tokenizer view provenance mismatch")
        _verify(reference, Tokenizer.from_file(str(target / "tokenizer.json")))
        loaded = _reference(target)
        _verify(reference, _backend(loaded))
        if (
            loaded.special_tokens_map != reference.special_tokens_map
            or loaded.chat_template != reference.chat_template
        ):
            raise ValueError("Tokenizer view changed special tokens or chat template")
        for child in source.iterdir():
            if child.name == "tokenizer.json":
                continue
            if (
                not (target / child.name).is_symlink()
                or (target / child.name).resolve() != child.resolve()
            ):
                raise ValueError("Tokenizer view source link mismatch")

    if target.exists():
        verify_view()
        return target
    temporary = Path(tempfile.mkdtemp(prefix="tokenizer-", dir=cache))
    try:
        for child in source.iterdir():
            if child.name in ("tokenizer.json", _MANIFEST):
                raise ValueError("Reserved tokenizer view filename in source")
            (temporary / child.name).symlink_to(child, target_is_directory=child.is_dir())
        backend.save(str(temporary / "tokenizer.json"))
        _verify(reference, Tokenizer.from_file(str(temporary / "tokenizer.json")))
        (temporary / _MANIFEST).write_text(json.dumps(manifest, sort_keys=True) + "\n")
        if _source_manifest(source) != manifest:
            raise ValueError("Tokenizer source changed during conversion")
        try:
            os.rename(temporary, target)
        except OSError:
            if not target.exists():
                raise
        verify_view()
        return target
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
