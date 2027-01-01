#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(os.environ.get('COMPBENCH_ROOT', 'third_party/T2I-CompBench')).resolve()
EVAL_ROOT = Path(os.environ.get('COMPBENCH_EVAL_ROOT', str(ROOT / 'generation' / 'eval_300'))).resolve()
PROMPTS = [
    x.strip()
    for x in (ROOT / 'examples' / 'dataset' / 'numeracy_val.txt').read_text(encoding='utf-8').splitlines()
    if x.strip()
]


def safe_unlink(path: Path) -> None:
    if path.is_symlink() or path.exists():
        path.unlink()


def ensure_clean_samples_dir(model_dir: Path) -> Path:
    samples = model_dir / 'samples'
    samples.mkdir(parents=True, exist_ok=True)
    for p in samples.glob('*.png'):
        p.unlink()
    return samples


def link_sdxl_or_lora(model_name: str, src_dir: Path) -> dict:
    out_dir = EVAL_ROOT / model_name
    samples = ensure_clean_samples_dir(out_dir)
    created = 0

    # Use exactly one image per prompt: qid 0,10,20,...,2990
    for prompt_idx, prompt in enumerate(PROMPTS):
        src_qid = prompt_idx * 10
        # original file has format "{prompt}_{qid:06d}.png"
        pattern = f"*_{src_qid:06d}.png"
        matches = list(src_dir.glob(pattern))
        # robust fallback when glob special chars become tricky
        if not matches:
            expected_name = f"{prompt}_{src_qid:06d}.png"
            cand = src_dir / expected_name
            if cand.exists():
                matches = [cand]
        if len(matches) != 1:
            continue

        dst = samples / f"{prompt}_{prompt_idx:06d}.png"
        safe_unlink(dst)
        dst.symlink_to(matches[0])
        created += 1

    return {
        'model': model_name,
        'samples_dir': str(samples),
        'images_linked': created,
    }


def link_countgen() -> dict:
    out_dir = EVAL_ROOT / 'countgen_300'
    samples = ensure_clean_samples_dir(out_dir)

    created = 0
    for part_idx in range(1, 11):
        base_seed = 42 + (part_idx - 1) * 30
        global_base = (part_idx - 1) * 30
        run_dir = ROOT / 'generation' / 'outputs' / f'countgen_split_part{part_idx:02d}_14287{19 + part_idx}.opbs'

        # If run id changes in future, fallback to newest partXX_*.opbs dir.
        if not run_dir.exists():
            cands = sorted((ROOT / 'generation' / 'outputs').glob(f'countgen_split_part{part_idx:02d}_*.opbs'))
            if not cands:
                continue
            run_dir = cands[-1]

        for local_idx in range(30):
            qid = global_base + local_idx
            seed = base_seed + local_idx
            prompt = PROMPTS[qid]
            cands = list(run_dir.glob(f'*_seed_{seed:06d}.png'))
            if len(cands) != 1:
                continue
            dst = samples / f"{prompt}_{qid:06d}.png"
            safe_unlink(dst)
            dst.symlink_to(cands[0])
            created += 1

    return {
        'model': 'countgen_300',
        'samples_dir': str(samples),
        'images_linked': created,
    }


def parse_score(score_path: Path) -> dict | None:
    if not score_path.exists():
        return None
    txt = score_path.read_text(encoding='utf-8').strip()
    m = re.search(r'avg:([0-9.]+)', txt)
    n = re.search(r'num:([0-9]+)', txt)
    if not m:
        return {'raw': txt}
    return {
        'avg': float(m.group(1)),
        'num': int(n.group(1)) if n else None,
        'raw': txt,
    }


def write_report(rows: list[dict]) -> None:
    csv_path = EVAL_ROOT / 'numeracy_300_comparison.csv'
    md_path = EVAL_ROOT / 'numeracy_300_comparison.md'

    headers = [
        'model',
        'samples_dir',
        'images_linked',
        'score_avg',
        'score_num',
        'score_txt_path',
    ]
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = [
        '# Numeracy 300 Comparison',
        '',
        '| Model | Images | Score(avg) | Score(num) | Score File |',
        '|---|---:|---:|---:|---|',
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['images_linked']} | {r['score_avg']} | {r['score_num']} | {r['score_txt_path']} |"
        )
    lines += [
        '',
        '## Notes',
        '- SDXL/LoRA use one image per prompt (qid%10==0) and are reindexed to qid 0..299.',
        '- CountGen uses the 10 split outputs and is normalized to prompt_qid format.',
        '- If score is `NA`, run `numeracy_eval.py` for that model directory and re-run this script.',
    ]
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    prep_rows = []
    prep_rows.append(link_sdxl_or_lora('sdxl_300', Path(os.environ.get('COMPBENCH_SDXL_SAMPLES', str(ROOT / 'generation' / 'outputs' / 'sdxl_full' / 'samples')))))
    prep_rows.append(link_sdxl_or_lora('lora_300', Path(os.environ.get('COMPBENCH_LORA_SAMPLES', str(ROOT / 'generation' / 'outputs' / 'lora_full' / 'samples')))))
    prep_rows.append(link_countgen())

    rows = []
    for r in prep_rows:
        score_path = Path(r['samples_dir']).parent / 'annotation_num' / 'score.txt'
        score = parse_score(score_path)
        rows.append(
            {
                'model': r['model'],
                'samples_dir': r['samples_dir'],
                'images_linked': r['images_linked'],
                'score_avg': score['avg'] if score and 'avg' in score else 'NA',
                'score_num': score['num'] if score and 'num' in score else 'NA',
                'score_txt_path': str(score_path) if score_path.exists() else 'NA',
            }
        )

    write_report(rows)

    print('Prepared samples and wrote:')
    print(EVAL_ROOT / 'numeracy_300_comparison.csv')
    print(EVAL_ROOT / 'numeracy_300_comparison.md')


if __name__ == '__main__':
    main()
