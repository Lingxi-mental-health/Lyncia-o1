"""Package a validated local candidate for manual submission; never submit a job."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

from harness_rl.r19_train import ROOT, load_config
from harness_rl.r19_trial import ENGINE_SHA, validate_manifest, verify_l2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l2-dir", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--credentials-file", required=True)
    parser.add_argument(
        "--prepare-blocked",
        action="store_true",
        help="Package a non-launchable draft with failed L2 evidence; never bypass its gate",
    )
    parser.add_argument("--gpu-python", default="3.12", help="Python major.minor on GPU nodes")
    args = parser.parse_args()
    major, _, minor = args.gpu_python.partition(".")
    if major != "3" or not minor.isdecimal():
        parser.error("--gpu-python must be 3.x")
    remote = Path("/workspace") / args.run_id
    output = Path("/workspace/artifacts") / args.run_id
    manifest = dict(
        version="r19-engineering/1",
        purpose="engineering",
        authorized=True,
        nodes=3,
        gpus_by_platform_rank=[1, 8, 8],
        updates=2,
        max_seconds=14400,
        output=str(output),
        run_id=args.run_id,
        engine_sha=ENGINE_SHA,
        source_files={"pending": "pending"},
        l2_receipt=str(remote / "l2-receipt.json"),
        l2_receipt_sha256="pending",
        manifest_path=str(remote / "trial-manifest.json"),
        credentials_file=args.credentials_file,
    )
    validate_manifest(manifest)
    result = json.loads((args.l2_dir / "result.json").read_text())
    receipt = dict(
        result,
        records=[json.loads((args.l2_dir / f"record-{i}.json").read_text()) for i in range(8)],
    )
    if args.prepare_blocked:
        if receipt.get("valid") is not False or len(receipt["records"]) != 8:
            raise ValueError(
                "blocked draft requires all eight records and explicit failed L2 evidence"
            )
        manifest["blocked_reason"] = receipt.get("reason", "L2 admission failed")
    else:
        verify_l2(receipt)
    args.bundle_dir.mkdir(parents=True, exist_ok=False)
    source = args.bundle_dir / args.run_id
    source.mkdir(mode=0o700)
    names = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--",
                "harness_rl",
                "patient",
                "exp/2026-11-20_r19-formal",
                "exp/2026-10-14_r18-train/scripts",
                "rubrics",
                "prompts",
                "patches",
                "scripts",
                "recipes",
                "bin",
                "pyproject.toml",
                "uv.lock",
                "exp/2026-08-21_gspo-qwen3omni-30b-r14-emotion14-150step/scripts",
            ],
            cwd=ROOT,
            timeout=30,
        )
        .decode()
        .split("\0")
    )
    hashes = {}
    for name in sorted(set(names) - {""}):
        original = ROOT / name
        if original.is_symlink() or not original.is_file() or ".env" in original.name:
            raise ValueError("unsafe or missing source: " + name)
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest["source_files"] = hashes
    evidence = source / "l2-receipt.json"
    evidence.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    evidence.chmod(0o600)
    manifest["l2_receipt_sha256"] = hashlib.sha256(evidence.read_bytes()).hexdigest()
    env = Path(load_config()["deployment"]["environment_prefix"])
    site = env / f"lib/python{args.gpu_python}/site-packages"
    libraries = (
        [site / "torch/lib"]
        + [site / "nvidia" / name / "lib" for name in ("nccl", "cudnn", "cublas", "nvshmem")]
        + [env / "targets/x86_64-linux/lib"]
    )
    command = (
        "set -euo pipefail\ncd "
        + shlex.quote(str(remote))
        + "\n"
        + "export PATH="
        + shlex.quote(str(env / "bin"))
        + ':"$PATH"\n'
        + 'export PYTHONPATH="$PWD"\n'
        + "export CUDA_HOME="
        + shlex.quote(str(env))
        + "\n"
        + 'export CUDA_PATH="$CUDA_HOME"\n'
        + "export LD_LIBRARY_PATH="
        + shlex.quote(":".join(map(str, libraries)))
        + ':"${LD_LIBRARY_PATH:-}"\n'
        + "exec "
        + shlex.join(
            [
                str(env / "bin/python"),
                "-m",
                "harness_rl.r19_trial",
                "bootstrap",
                "--manifest",
                manifest["manifest_path"],
            ]
        )
        + "\n"
    )
    (args.bundle_dir / "baige-command.sh").write_text(command)
    launch = source / "manual-launch.sh"
    launch.write_text("#!/bin/bash\n" + command)
    hashes[launch.name] = hashlib.sha256(launch.read_bytes()).hexdigest()
    (source / "trial-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with tarfile.open(args.bundle_dir / (args.run_id + ".tar.gz"), "w:gz") as archive:
        archive.add(source, arcname=args.run_id)
    print(json.dumps(dict(bundle=str(args.bundle_dir), source_files=len(hashes), submitted=False)))


if __name__ == "__main__":
    main()
