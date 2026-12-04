"""Use the Skill sampler, then add one witness per CSA-specific boundary."""
import argparse
import json
from pathlib import Path
from sample_smoke_cases import sample_smoke_cases


def select(input_path, output_path):
    cases = json.loads(input_path.read_text())
    sample = sample_smoke_cases(input_path, output_path, normal_count=25, boundary_mode='smart', seed=8801)
    must_cover = ['empty-visible', 'invalid-physical-pages', 'large-score', 'negative-nonterminator',
                  'topk1d-scale', 'decode-kv128', 'prefill-129']
    for name in must_cover:
        if not any(case['strategy']['csa']['name'] == name for case in sample):
            sample.append(next(case for case in cases if case['strategy']['csa']['name'] == name))
    # ATK single-process ranges address positional case IDs. Preserve the full ID separately.
    for i, case in enumerate(sample):
        case['strategy']['full_id'], case['id'] = case['id'], i
    output_path.write_text(json.dumps(sample, indent=2))
    print(f'{len(sample)} cases selected (seed 8801)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    select(args.input, args.output)
