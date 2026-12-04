"""Check irregular TND spans, partial physical pages and length updates after capture."""
import argparse
import gc
import json
from pathlib import Path
import sys

import torch
import torch_npu

from csa_golden import page_planes, run as golden
from qsmla_model_graph import attention
from validate_csa import pool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from cann_comparison.bench import case_indices


CASES = [(7, 6, 2047), (4, 15, 2049), (2, 1023, 4095), (2, 2051, 1025),
         (1, 1025, 10241), (9, 1025, 32769), (3, 4093, 100003),
         (1, 8191, 100003), (1, 8191, 1048573), (20, 6, 1048573)]


def reference_rows(span, ori_lens, cmp_lens):
    rows = set()
    for seq, (ori, cmp) in enumerate(zip(ori_lens, cmp_lens)):
        rows_here = set(range(span)) if span <= 16 else {0, 1, 127, 128, span//2, span-2, span-1}
        for length in (ori, cmp):
            rows_here.update((span-length-1, span-length, span-length+127, span-length+128))
        rows.update(seq*span+r for r in rows_here if 0 <= r < span)
    total = span * len(ori_lens)
    rows.update(r for cut in range(8192, total, 8192) for r in (cut-1, cut))
    return sorted(rows)


def compare(q, banks, tables, ids, span, ol, cl, picks, y, lse):
    rows = torch.tensor(picks, device=y.device)
    actual = y.index_select(0, rows).cpu().double().flatten(1)
    actual_lse = lse.index_select(1, rows).cpu().double()
    args = dict(ori_kv=banks[0], cmp_kv=banks[1], ori_block_table=tables[0], cmp_block_table=tables[1],
                cmp_sparse_indices=ids, seqused_q=torch.full((len(ol),), span),
                seqused_ori_kv=ol, seqused_cmp_kv=cl, rows=picks, return_softmax_lse=True)
    metrics = {}
    for fp64, name, limit in ((False, 'same', .012), (True, 'fp64', .014)):
        ref_y, ref_lse = golden(q, fp64=fp64, **args)
        ref_y = ref_y.double().flatten(1)
        error = ((actual-ref_y).norm(dim=1) / ref_y.norm(dim=1).clamp_min(1.e-8)).max().item()
        lse_error = (actual_lse-ref_lse.double()).abs().max().item()
        assert error < limit and lse_error < 1.e-4, (name, error, lse_error, picks)
        metrics[name+'_y_l2'] = error
        metrics[name+'_lse_abs'] = lse_error
    return metrics


@torch.inference_mode()
def check(case, card):
    b, span, k = case
    dev = f'npu:{card}'
    torch.manual_seed(19073 + span + k)
    width = (k+127)//128
    pages = b*width
    q = torch.randn(67, 64, 576, dtype=torch.bfloat16).repeat((b*span+66)//67, 1, 1)[:b*span]
    banks = [pool(16), pool(16)]
    pools = [x.to(dev).repeat((pages+15)//16, 1, 1, 1)[:pages] for x in banks]
    ids, ot, ct, _ = case_indices(b, span, k)
    tables = [torch.from_numpy(t) for t in (ot, ct)]
    for table in tables:
        assert table.shape == (b, width) and table.unique().numel() == pages
    ref_tables = [t % 16 for t in tables]
    ids = torch.from_numpy(ids).reshape(b*span, 2048)
    end = (k-span+1+torch.arange(span, dtype=torch.int32)).clamp_min(0).repeat(b)
    # Probe the last visible token, the first masked token and invalid tail lanes.
    ids[:, 0] = (end-1).clamp_min(0)
    ids[:, 1] = end
    ids[:, 2] = k
    ids[:, 3] = (end-2).clamp_min(0)
    initial = torch.full((b,), k, dtype=torch.int32)
    ol, cl = initial.clone(), initial.clone()
    inputs = [q.to(dev), *pools, *(x.to(dev) for x in (*tables, ids, ol, cl))]
    attention(*inputs, True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, lse = attention(*inputs, True)

    tail = k % 128
    assert tail and width*128 > k
    last_pages = [t[:, -1].tolist() for t in tables]
    seq = torch.arange(b, dtype=torch.int32)
    previous = None
    for stage in ('initial', 'tail-poison', 'shorten', 'regrow'):
        if stage == 'tail-poison':
            for cache, last in zip(pools, last_pages):
                payload, codes = page_planes(cache)
                for page in last:
                    payload[page, tail:].fill_(0)
                    codes[page, tail:].fill_(135)
                    payload[page, tail:, :512].fill_(0x48)  # finite E4M3, far from the original values
        if stage == 'shorten':
            for cache, bank, last in zip(pools, banks, last_pages):
                for page in last:
                    cache[page].copy_(bank[page % 16])
            ol = initial - 131 - 11*(seq % 7)
            cl = initial - 259 - 7*(seq % 11)
        if stage == 'regrow':
            ol = initial - 1 - (seq % 7)
            cl = initial - 2 - (seq % 5)
        if stage in ('shorten', 'regrow'):
            inputs[-2].copy_(ol)
            inputs[-1].copy_(cl)
        graph.replay()
        ey, el = attention(*inputs, True)
        torch.npu.synchronize()
        assert torch.equal(ey, y) and torch.equal(el, lse), (case, stage, 'eager vs graph')
        picks = reference_rows(span, ol.tolist(), cl.tolist())
        record = dict(case=case, card=card, stage=stage, rows=b*span, pages_per_sequence=width,
                      ori_lengths=ol.tolist(), cmp_lengths=cl.tolist(), eager_graph_bitwise=True)
        if stage == 'tail-poison':
            assert torch.equal(ey, previous[0]) and torch.equal(el, previous[1]), (case, 'padding changed output')
            record['tail_invariant_bitwise'] = True
        else:
            if previous is not None:
                assert not torch.equal(ey, previous[0]), (case, stage, 'stale length')
            record.update(compare(q, banks, ref_tables, ids, span, ol, cl, picks, ey, el))
            record['golden_rows'] = picks
        previous = (ey, el)
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--card', type=int, default=0)
    parser.add_argument('--case', type=int, nargs=3, metavar=('B', 'S1', 'S2'))
    parser.add_argument('--list', action='store_true', help='print the reusable model case manifest')
    args = parser.parse_args()
    if args.list:
        for case in CASES:
            print(*case)
        sys.exit(0)
    torch.npu.set_device(args.card)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    for case in ([tuple(args.case)] if args.case else CASES):
        check(case, args.card)
        gc.collect()
        torch.npu.empty_cache()
