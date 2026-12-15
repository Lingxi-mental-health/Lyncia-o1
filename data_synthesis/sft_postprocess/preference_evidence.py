"""Locate citations without rewriting evidence or treating retrieval as semantic approval."""
from __future__ import annotations

import re

OMISSION_MARKERS = {'（无相关内容）', '(无相关内容)', '无相关内容'}


def compact(text: str) -> tuple[str, list[int]]:
    """Ignore layout whitespace, but never join separate ASCII words or numbers."""
    chars, positions = [], []
    for index, char in enumerate(text):
        if char.isspace():
            following = index + 1
            while following < len(text) and text[following].isspace():
                following += 1
            left = text[index - 1] if index else ''
            right = text[following] if following < len(text) else ''
            if (left and right and left.isascii() and right.isascii()
                    and left.isalnum() and right.isalnum()):
                chars.append(' ')
                positions.append(index)
            continue
        chars.append(char)
        positions.append(index)
    return ''.join(chars), positions


def boundary_flags(source: str, start: int, end: int) -> list[str]:
    flags = []
    if re.search(r'(?:不|没|未|无|非|not\s+|never\s+|no\s+)$', source[:start], re.I):
        flags.append('negation_immediately_before_excerpt')
    if ((start and source[start - 1].isdigit() and source[start].isdigit())
            or (end < len(source) and source[end - 1].isdigit() and source[end].isdigit())):
        flags.append('number_split_at_excerpt_boundary')
    return flags


def locate_quote(quote: str, source: str, *, allow_terminal_period: bool = False) -> dict:
    """Return source offsets and omitted text. No edit distance or synonym matching."""
    if not isinstance(quote, str) or not quote.strip() or not isinstance(source, str):
        raise ValueError('quote and source must be nonempty text')
    base = dict(original_quote=quote, spans=[], omitted=[], semantic_approval=False)
    if quote.strip() in OMISSION_MARKERS:
        return dict(base, status='omission_marker', format_recoverable=False, review_flags=['not_a_quote'])
    start = source.find(quote)
    if start >= 0:
        return dict(base, status='exact', format_recoverable=True,
                    review_flags=boundary_flags(source, start, start + len(quote)),
                    spans=[dict(start=start, end=start + len(quote), text=quote)])
    clean, offsets = compact(source)
    needle, _ = compact(quote)
    start = clean.find(needle) if needle else -1
    if start >= 0:
        a, b = offsets[start], offsets[start + len(needle) - 1] + 1
        return dict(base, status='whitespace_equivalent', format_recoverable=True, review_flags=boundary_flags(source, a, b),
                    spans=[dict(start=a, end=b, text=source[a:b])])
    if allow_terminal_period and quote.endswith('。') and len(quote) > 1:
        body = quote[:-1]
        start = source.find(body)
        end = start + len(body)
        if (start >= 0 and source.count(body) == 1
                and (end == len(source) or source[end] in '。！？!?\n\r”」』')):
            return dict(base, status='terminal_period_equivalent', format_recoverable=True,
                        review_flags=boundary_flags(source, start, end),
                        spans=[dict(start=start, end=end, text=body)])
    pieces = [compact(p)[0] for p in re.split(r'(?:…+|\.{3,})', quote) if p.strip()]
    # Short fragments are too ambiguous to recover as a meaningful excerpt.
    if len(pieces) < 2 or any(len(p) < 4 for p in pieces):
        return dict(base, status='unmatched', format_recoverable=False, review_flags=['manual_diagnosis_required'])
    spans, cursor = [], 0
    for piece in pieces:
        found = clean.find(piece, cursor)
        if found < 0:
            return dict(base, status='unmatched', format_recoverable=False, review_flags=['fragment_missing_or_reordered'])
        a, b = offsets[found], offsets[found + len(piece) - 1] + 1
        spans.append(dict(start=a, end=b, text=source[a:b]))
        cursor = found + len(piece)
    gaps = [dict(start=a['end'], end=b['start'], text=source[a['end']:b['start']])
            for a, b in zip(spans, spans[1:])]
    flags = ['excerpt_meaning_not_verified'] + boundary_flags(source, spans[0]['start'], spans[-1]['end'])
    if any(re.search(r'不|没|未|无|并非|不能|\b(?:not|no|never)\b', g['text'], re.I) for g in gaps):
        flags.append('negation_in_omitted_text')
    if any(re.search(r'\d', g['text']) for g in gaps):
        flags.append('number_in_omitted_text')
    return dict(base, status='ordered_excerpt', format_recoverable=True, spans=spans, omitted=gaps, review_flags=flags)


def locate_reference(ref: dict, context: dict, *, allow_terminal_period: bool = False) -> dict:
    if not isinstance(ref, dict) or set(ref) != {'source_id', 'quote'} or not isinstance(ref['source_id'], str):
        raise ValueError('invalid source reference')
    texts = {s['id']: s['text'] for s in context['sources']}
    declared = ref['source_id']
    result = locate_quote(ref['quote'], texts.get(declared, ''), allow_terminal_period=allow_terminal_period)
    if result['format_recoverable'] or result['status'] == 'omission_marker':
        return dict(result, declared_source_id=declared)
    alternatives = []
    for key, text in texts.items():
        if key != declared:
            match = locate_quote(ref['quote'], text, allow_terminal_period=allow_terminal_period)
            if match['format_recoverable']:
                alternatives.append(dict(source_id=key, match=match))
    if alternatives:
        return dict(result, status='wrong_source', declared_source_id=declared,
                    alternatives=alternatives, review_flags=['source_id_not_corrected'])
    return dict(result, declared_source_id=declared)


def require_located(result: dict) -> None:
    if not result['format_recoverable']:
        raise ValueError('citation does not match the declared source')
    if {'negation_in_omitted_text', 'number_in_omitted_text', 'negation_immediately_before_excerpt',
        'number_split_at_excerpt_boundary'} & set(result['review_flags']):
        raise ValueError('excerpt omits negation or numbers; semantic review required')
