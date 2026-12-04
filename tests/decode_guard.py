"""Double-reference Decode regression, including device-side metadata updates at replay."""
import argparse
import json
import signal
import faulthandler
import sys
import torch
import torch_npu
import qsmla
from qsmla_csa_model import attention
from validate_csa import data, metrics
import csa_golden


def check(batch, device, fp8, scale, ori_len):
    torch.manual_seed(2403 + batch)
    q, kw = data([6] * batch, [ori_len] * batch, [1024] * batch, 3, cumulative=False)
    if scale is not None:
        kw['softmax_scale'] = scale
    if fp8:
        for key in ('ori_kv', 'cmp_kv'):
            kw[key] = kw[key].view(torch.float8_e4m3fn)
    ids = kw['cmp_sparse_indices']
    ids[::5, 8] = -1
    ids[1::5, 31] = 1201
    ids[2::5, 11] = -7
    ids[3::5, 19] = ids[3::5, 20]
    kw['ori_block_table'][0, -2] = -1
    kw['cmp_block_table'][0, 5] = len(kw['cmp_kv'])
    argnames = ('ori_kv', 'cmp_kv', 'ori_block_table', 'cmp_block_table', 'cmp_sparse_indices',
                'seqused_ori_kv', 'seqused_cmp_kv')
    args = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
    qd = q.to(device)
    ts = (qd, *(args[k] for k in argnames))
    print('warm', batch, flush=True, file=sys.stderr)
    for lse in (False, True):
        warm = attention(*ts, lse, scale)
        torch.npu.synchronize()
        del warm
        print('warmed', batch, lse, flush=True, file=sys.stderr)
    graphs = {}
    for lse in (False, True):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            outputs = attention(*ts, lse, scale)
        graph.replay()
        torch.npu.synchronize()
        graphs[lse] = graph, outputs
        print('captured', batch, lse, flush=True, file=sys.stderr)
    picks = sorted({i for i in (0,1,2,3,4,5,6,7,30,31,32,33,34,35,62,63,64,65,95,96,len(q)-2,len(q)-1) if 0 <= i < len(q)})
    for state in ('ordinary', 'large', 'empty', 'restored'):
        signal.alarm(60)
        if state == 'large':
            q[::2] *= 50
            qd.copy_(q)
        elif state == 'empty':
            for k in ('seqused_ori_kv', 'seqused_cmp_kv'):
                kw[k].zero_()
                args[k].copy_(kw[k])
        elif state == 'restored':
            for k, lengths in [('seqused_ori_kv', [129, 7, ori_len, 0]),
                               ('seqused_cmp_kv', [0, 511, 903, 127])]:
                kw[k].copy_(torch.tensor((lengths * batch)[:batch], dtype=torch.int32))
                args[k].copy_(kw[k])
            kw['ori_block_table'] = kw['ori_block_table'].flip(-1).contiguous()
            kw['cmp_block_table'] = kw['cmp_block_table'].flip(-1).contiguous()
            ids[0, :2] = torch.tensor([-1, 19], dtype=torch.int32)
            for k in ('ori_block_table', 'cmp_block_table', 'cmp_sparse_indices'):
                args[k].copy_(kw[k])
        results = {}
        for lse, (g, out) in graphs.items():
            g.replay()
            eager = qsmla.run(qd, **args, return_softmax_lse=lse)
            gy, gl = (v.cpu() for v in out)
            ey, el = (v.cpu() for v in eager)
            assert torch.equal(gy, ey) and torch.equal(gl, el), (batch, state, lse, 'graph')
            results[lse] = gy, gl
        y, l = results[True]
        assert results[False][1].numel() == 0 and torch.equal(results[False][0], y), (state, 'lse switch')
        assert torch.isfinite(y).all() and torch.isfinite(l).all()
        if state == 'empty':
            assert y.count_nonzero() == 0 and l.count_nonzero() == 0
        same, sl = csa_golden.run(q, **kw, rows=picks, return_softmax_lse=True)
        high, _ = csa_golden.run(q, **kw, rows=picks, return_softmax_lse=True, fp64=True)
        rs, rf = metrics(y[picks], same)[0], metrics(y[picks], high)[0]
        ld = (l[:, picks] - sl).abs().max().item()
        stressed = state in ('large', 'restored')
        assert rs < .012 and rf < (.07 if stressed else .014) and ld < (.001 if stressed else .0001), (batch, state, rs, rf, ld)
        print(json.dumps(dict(status='PASS', batch=batch, state=state, fp8=fp8, ori_len=ori_len,
                              scale=scale, same_rel=rs, fp64_rel=rf, lse_abs=ld, graph_bitwise=True,
                              query_rows=len(q), sampled_rows=picks, max_reference_lse=sl.max().item())), flush=True)
        signal.alarm(0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('card', type=int)
    args = ap.parse_args()
    device = f'npu:{args.card}'
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    stream = torch.npu.Stream(device=device)
    faulthandler.dump_traceback_later(45, repeat=True)
    with torch.inference_mode(), torch.npu.stream(stream):
        for batch, fp8, scale, ori_len in [(1, False, None, 1024), (6, True, .036, 1536), (20, False, None, 1024)]:
            check(batch, device, fp8, scale, ori_len)
