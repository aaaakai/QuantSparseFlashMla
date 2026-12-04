"""Run with the implementation/ and reference/ directories on PYTHONPATH."""
import argparse
import json
import math
from itertools import accumulate
import torch
import torch_npu
import qsmla
import csa_golden as gold


def pool(n):
    # Independent random page contents plus a per-page permutation for large caches.
    patterns = min(n, 47)
    raw = gold.pack_pages(torch.randn(patterns, 128, 512).to(torch.float8_e4m3fn),
                          torch.randn(patterns, 128, 64).bfloat16(),
                          torch.randint(124, 129, (patterns, 128, 8), dtype=torch.uint8))
    return raw if n == patterns else raw[torch.randint(patterns, (n,))]


def data(qs, os, cs, mask, edge=False, explicit=False, cumulative=True):
    total = sum(qs)
    kw = dict(cmp_ratio=1, cmp_mask_mode=mask)
    offsets = list(accumulate(qs, initial=0))
    if cumulative:
        kw['cu_seqlens_q'] = torch.tensor(offsets, dtype=torch.int32)
    else:
        kw['seqused_q'] = torch.tensor(qs, dtype=torch.int32)
    for name, lens in [('ori', os), ('cmp', cs)]:
        width = max(1, math.ceil(max(lens)/128))
        pages = len(qs)*width
        kw[name+'_kv'] = pool(pages)
        kw[name+'_block_table'] = torch.randperm(pages, dtype=torch.int32).view(len(qs), width)
        kw['seqused_'+name+'_kv'] = torch.tensor(lens, dtype=torch.int32)
    ids = torch.empty(total, 2048, dtype=torch.int32)
    lengths = torch.full((total, 1), 2048, dtype=torch.int32)
    for b, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        ids[lo:hi].random_(max(1, cs[b]))
        if edge:
            for i, row in enumerate(range(lo,hi)):
                visible = cs[b] if mask == 0 else cs[b]+row-hi+1
                prefix = [0, max(visible-1,0), max(visible,0), 0, -1, max(visible-2,0)]
                if i % 5 == 0: prefix[0] = -1
                if i % 5 == 2: prefix = [0,0,0,0,0,0]
                ids[row,:len(prefix)] = torch.tensor(prefix)
                if i % 5 == 1: lengths[row] = 2
                if i % 5 == 3: lengths[row] = 0
    if explicit:
        kw['cmp_topk_length'] = lengths
    kw['cmp_sparse_indices'] = ids.view(total, 1, 2048) if cumulative else ids
    q = torch.randn(total, 64, 576).bfloat16()
    return q, kw


def metrics(y, z):
    diff = y.double()-z.double()
    rel = diff.flatten(1).norm(dim=1)/z.double().flatten(1).norm(dim=1).clamp_min(1e-8)
    return float(rel.max()), float(diff.abs().max())


def verify(name, qs, os, cs, mask=3, edge=False, explicit=False, cumulative=True, all_rows=False, flip=False):
    q,kw = data(qs,os,cs,mask,edge,explicit,cumulative)
    if name == 'bad-pages':
        kw['ori_block_table'][0,-1] = -1
        kw['cmp_block_table'][0,0] = len(kw['cmp_kv'])
    if name == 'large-scores': q *= 50
    picks = list(range(len(q))) if all_rows else sorted(set(i for i in [0,1,5,126,127,128,255,256,len(q)//2,len(q)-1] if i < len(q)))
    inputs = {k:v.to(args.device) if isinstance(v,torch.Tensor) else v for k,v in kw.items()}
    q_npu = q.to(args.device)
    y,l = qsmla.run(q_npu,**inputs,return_softmax_lse=True)
    torch.npu.synchronize()
    assert torch.isfinite(y).all().item() and torch.isfinite(l).all().item()
    idx = torch.tensor(picks,device=args.device)
    a,b = y.index_select(0,idx).cpu(),l.index_select(1,idx).cpu()
    if flip:
        other,empty = qsmla.run(q_npu,**inputs,return_softmax_lse=False)
        assert empty.numel() == 0 and torch.equal(other,y), name
    same,ls = gold.run(q,**kw,return_softmax_lse=True,rows=picks)
    ideal,li = gold.run(q,**kw,return_softmax_lse=True,rows=picks,fp64=True)
    rel,ma=metrics(a,same); r64,_=metrics(a,ideal); ld=(b-ls).abs().max().item()
    print(json.dumps(dict(name=name,q=qs,ori=os,cmp=cs,rows_run=len(q),rows_compared=len(picks),same_rel=rel,same_abs=ma,fp64_rel=r64,lse_abs=ld,lse_switch=flip)),flush=True)
    assert rel < .012 and r64 < (.07 if name=='large-scores' else .014) and ld < (.001 if name=='large-scores' else .0001), (name,rel,r64,ld)


if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='npu:4');ap.add_argument('--models',action='store_true');ap.add_argument('--max-decode',action='store_true');args=ap.parse_args()
    torch.manual_seed(8801);torch.set_num_threads(3);torch.npu.set_device(args.device);torch.npu.set_compile_mode(jit_compile=False)
    if args.max_decode:
        torch.manual_seed(2026)
        verify('decode-B20-1M',[6]*20,[1048576]*20,[1048576]*20,all_rows=True)
    elif args.models:
        for name,b,s,k in [('decode-1M',1,6,1048576),('decode-B20',20,6,10240),('prefill-1K',1,1024,1024),('prefill-4K',1,4096,10240),('prefill-8K',1,8192,102400)]:
            verify(name,[s]*b,[k]*b,[k]*b,all_rows=(s==6),flip=(name=='decode-1M'))
    else:
        for mode in [3,0]:
            verify('ragged-'+str(mode),[0,9,8,5,2],[0,0,130,9,0],[0,6,2049,0,0],mode,True,True,all_rows=True,flip=True)
        for k in [1,127,128,129,2047,2048,2049,4097]:
            verify('boundary-'+str(k),[6],[k],[k],cumulative=False,all_rows=True,flip=True)
        verify('bad-pages',[6],[256],[256],edge=True,all_rows=True)
        verify('large-scores',[6],[1024],[4096],all_rows=True)
