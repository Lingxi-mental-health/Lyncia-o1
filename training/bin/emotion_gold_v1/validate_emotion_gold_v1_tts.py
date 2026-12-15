#!/usr/bin/env python3
"""Validate full audio release against source gold and decode every file."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from generate_emotion_gold_v1_audio import digest, probe, atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', type=Path, default=Path('artifacts/emotion_gold_set_v1/emotion_gold_set_v1.gold.jsonl'))
    ap.add_argument('--output', type=Path, default=Path('artifacts/emotion_gold_set_v1/tts_full1500_gold_v2_voices'))
    args = ap.parse_args()
    gold = [json.loads(x) for x in args.gold.read_text().splitlines() if x.strip()]
    rows = [json.loads(x) for x in (args.output/'manifest.jsonl').read_text().splitlines() if x.strip()]
    source = {r['id']: r for r in gold}
    assert len(rows) == len(source) == len({r['id'] for r in rows}) == 1500
    assert {r['id'] for r in rows} == set(source)

    def check(row):
        original = source[row['id']]
        assert row['status'] == 'ok', row['id']
        assert row['source_sha256'] == digest(original), row['id']
        for key in ('text', 'speaker', 'label', 'split_group'):
            assert row[key] == original[key], (row['id'], key)
        assert row['voice_gender'] == original['speaker']['gender']
        path = args.output / row['audio_file']
        info = probe(path)
        assert info == row['audio_qa'], row['id']
        assert info['sample_rate'] == 24000 and info['channels'] == 1
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'],
                       capture_output=True, check=True)
        return info

    with ThreadPoolExecutor(max_workers=8) as pool:
        infos = list(pool.map(check, rows))
    qa = {'status': 'passed', 'rows': len(rows), 'decoded': len(infos),
          'reused_smoke': sum(bool(r.get('reused_from_smoke')) for r in rows),
          'duration_seconds': sum(i['duration_seconds'] for i in infos),
          'duration_min_seconds': min(i['duration_seconds'] for i in infos),
          'duration_max_seconds': max(i['duration_seconds'] for i in infos),
          'bytes': sum(i['bytes'] for i in infos),
          'labels': dict(Counter(r['label'] for r in rows)),
          'genders': dict(Counter(r['voice_gender'] for r in rows)),
          'voices': dict(Counter(r['voice_name'] for r in rows)),
          'limitations': 'Technical QA only; full-set human listening and independent ASR not performed.'}
    atomic_json(args.output/'qa.json', qa)
    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
