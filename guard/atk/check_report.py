"""Fail closed on missing cases, missing golden roles, or a native ATK precision failure."""
import argparse
import ast
import json
from pathlib import Path

import openpyxl
import yaml
from recipes import recipes


def verify_matrix(filename):
    cases = json.loads(Path(filename).read_text())
    cfg = yaml.safe_load(Path(__file__).with_name('test_qsmla_csa.yaml').read_text())
    specs = recipes()
    if [case['strategy']['csa'] for case in cases] != specs or len({s['name'] for s in specs}) != len(specs):
        raise ValueError('generated JSON does not match the complete recipe matrix')
    for i, case in enumerate(cases):
        if case['id'] != i or case['standard']['acc'] != cfg['standard']['acc']:
            raise ValueError(f'case {i} has unexpected id or precision policy')
    return cases


def summarize(xlsx, cases, audit_dir):
    book = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    rows = iter(book['statistic'].values)
    header = next(rows)
    records = {}
    for values in rows:
        row = dict(zip(header, values))
        i = row['编号']
        if i in records:
            raise ValueError(f'duplicate row {i}')
        records[i] = row
    book.close()
    if set(records) != {c['id'] for c in cases}:
        raise ValueError('missing or unexpected case id in native ATK report')
    results = []
    for case in cases:
        i, spec = case['id'], case['strategy']['csa']
        row = records[i]
        raw = row['精度详情']
        details = ast.literal_eval(raw).get('cpu_0', []) if raw else []
        names = ['Y', 'LSE'] if spec['lse'] else ['Y']
        items = {x['filename']: x for x in details}
        checked = {}
        audit_ok = True
        count = len(spec['rows']) if spec['rows'] is not None else sum(spec['q'])
        for role in ('npu', 'cpu', 'fp64'):
            path = audit_dir / f"{spec['name']}.{role}.json"
            if not path.is_file():
                audit_ok = False
                continue
            event = json.loads(path.read_text())
            types = ['torch.float64'] * 2 if role == 'fp64' else ['torch.bfloat16', 'torch.float32']
            shapes = [[count, 64, 512], [1, count, 64]]
            outputs = [dict(shape=shapes[j], dtype=types[j]) for j in range(len(names))]
            audit_ok &= (event['outputs'] == outputs and event['role'] == role and event['case'] == spec['name']
                         and event['seed'] == spec['seed'] and event['rows'] == (spec['rows'] or sum(spec['q'])))
        for j, name in enumerate(names):
            checked[name] = items.get(f'output_{j}.pt', {})
        detail_ok = len(details) == len(names) and all(d.get('result') is True for d in checked.values())
        native = row['cpu_0_精度通过']
        ok = row['运行结果'] == 'SUCCESS' and native is True and audit_ok and detail_ok
        results.append(dict(id=i, case=spec['name'], seed=spec['seed'], status='PASS' if ok else 'FAIL',
                            total_rows=sum(spec['q']), checked_rows=count, selected_rows=spec['rows'], audit_ok=audit_ok,
                            native_status=row['运行结果'], native_accuracy=native, failure=row['失败原因'], outputs=checked))
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', type=Path)
    ap.add_argument('--xlsx', type=Path)
    ap.add_argument('--audit', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int)
    ap.add_argument('--subset', type=Path)
    args = ap.parse_args()
    cases = verify_matrix(args.cases)
    if args.subset:
        subset = json.loads(args.subset.read_text())
        assert len({c['strategy']['full_id'] for c in subset}) == len(subset) > 0
        for i, c in enumerate(subset):
            original = cases[c['strategy']['full_id']]
            if c['id'] != i or c['strategy']['csa'] != original['strategy']['csa'] or c['standard'] != original['standard']:
                raise ValueError('smoke case and full manifest differ')
        cases = subset
    if args.xlsx:
        selected = cases[args.start:args.end]
        if not selected:
            ap.error('empty case range')
        results = summarize(args.xlsx, selected, args.audit)
        failures = [r['case'] for r in results if r['status'] != 'PASS']
        report = dict(standard='cv_fused_double_benchmark', thresholds=cases[0]['standard']['acc'], total=len(results),
                      passed=len(results)-len(failures), failed=len(failures), failures=failures, cases=results)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(f"{report['passed']}/{report['total']} PASS", failures)
        raise SystemExit(1 if failures else 0)
