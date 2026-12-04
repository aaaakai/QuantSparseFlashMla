import argparse
import json
import torch
import torch_npu
import qsmla
from qsmla_model_graph import attention
from validate_csa import data, metrics
import csa_golden as gold


def run(card, compiled=False):
    d = f'npu:{card}'
    torch.npu.set_device(d)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    torch.manual_seed(8801)
    q, kw = data([6, 6], [253, 136], [187, 257], 3, edge=True)
    kw['ori_block_table'][0, 0] = -1
    kw['cmp_block_table'][1, 0] = len(kw['cmp_kv'])
    names = ('ori_kv', 'cmp_kv', 'ori_block_table', 'cmp_block_table', 'cmp_sparse_indices', 'seqused_ori_kv', 'seqused_cmp_kv')
    args = [x.to(d) for x in (q, *(kw[k] for k in names))]
    attention(*args, True)
    torch.npu.synchronize()
    if compiled:
        fn = torch.compile(attention, backend='npugraph_ex', fullgraph=True, dynamic=False)
        fn(*args, True)
    else:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = attention(*args, True)
    records = []
    for change in ('initial', 'lengths', 'pages', 'indices', 'query'):
        if change == 'lengths':
            kw[names[5]].copy_(torch.tensor([0, 133]))
            kw[names[6]].copy_(torch.tensor([3, 253]))
        if change == 'pages':
            for key in names[2:4]:
                kw[key].copy_(kw[key].flip([1]))
        if change == 'indices':
            kw[names[4]][:, :, :3] = torch.tensor([130, 10, -1])
        if change == 'query':
            q.neg_()
        for dst, src in zip(args, (q, *(kw[k] for k in names))):
            dst.copy_(src)
        if compiled:
            outputs = fn(*args, True)
        else:
            graph.replay()
        y, l = [v.cpu() for v in outputs]
        ekw = dict(kw, **{k:v for k,v in zip(names,args[1:])}, cu_seqlens_q=kw['cu_seqlens_q'].to(d))
        ey, el = qsmla.run(args[0], **ekw, return_softmax_lse=True)
        sy, sl = gold.run(q, **kw, return_softmax_lse=True)
        fy, _ = gold.run(q, **kw, return_softmax_lse=True, fp64=True)
        es, ss, fs = (metrics(y, v)[0] for v in (ey.cpu(), sy, fy))
        ld = max((l-sl).abs().max().item(), (l-el.cpu()).abs().max().item())
        rec = dict(change=change, eager=es, same_precision=ss, fp64=fs, lse_abs=ld)
        print(json.dumps(rec), flush=True)
        assert es < .012 and ss < .012 and fs < .014 and ld < .0001, rec
        if records:
            assert not torch.equal(prev,y), change
        prev = y.clone()
        records.append(rec)
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('card', type=int)
    p.add_argument('--compiled', action='store_true')
    a = p.parse_args()
    with torch.inference_mode():
        run(a.card, a.compiled)
