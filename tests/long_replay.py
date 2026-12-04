"""Check real full-size pools with distinct pages, aliases and in-place graph inputs."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu

from csa_golden import run as golden
from qsmla_csa_model import attention
from validate_csa import pool


def make_pages(count, device, salt):
    # Include distant pages with identical low bits and both ends of the real pool.
    physical = torch.tensor([0, 16, 32, count//4, count//2, count//2+16,
                             count-49, count-33, count-17, count-2, count-1],dtype=torch.int64)
    assert len(physical.unique())==len(physical)
    small = pool(len(physical))
    big = torch.empty((count,128,1,648),dtype=torch.uint8,device=device)
    for i,p in enumerate(physical.tolist()):
        big[p].copy_(small[i])
    return physical,small,big


def test(b, span, k, device, dtype):
    width=k//128
    n=b*span
    ori=make_pages(b*width,device,0)
    cmp=make_pages(b*width,device,1)
    qt=torch.randn(61,64,576,dtype=torch.bfloat16)
    q=qt.to(device).repeat((n+60)//61,1,1)[:n]
    page_maps=[torch.empty((b,width),dtype=torch.int32,device=device) for _ in (0,1)]
    idx=torch.empty((n,2048),dtype=torch.int32,device=device)
    ol,cl=(torch.empty(b,dtype=torch.int32,device=device) for _ in (0,1))
    args=(q,ori[2].view(dtype),cmp[2].view(dtype),*page_maps,idx,ol,cl,True)
    query_rows=sorted({i*span+t for i in range(b) for t in (0,span//2,span-1)})
    seq=[i//span for i in query_rows]
    picks=torch.tensor(query_rows,device=device)
    qa=qt[[i%61 for i in query_rows]]
    graph=None; previous=None
    for state in range(2):
        refs=[]
        for side,(phys,small,big) in enumerate((ori,cmp)):
            if state:
                fresh=pool(2)
                for j,slot in enumerate((1,len(phys)-1)):
                    small[slot].copy_(fresh[j]); big[int(phys[slot])].copy_(fresh[j])
            logical=torch.arange(width)[None,:]+(3+side)*torch.arange(b)[:,None]+side+2*state
            ref=(logical%len(phys)).int()
            actual=phys[ref.long()].int()
            for col,bad in ((0,-1),(1,len(big)),(width-2,len(big)+16)):
                actual[:,col]=bad;ref[:,col]=-1
            # Duplicate physical pages within a sequence and across sequences.
            actual[:,3]=actual[:,2];ref[:,3]=ref[:,2]
            page_maps[side].copy_(actual);refs.append(ref)
        lens_o=[k-(i*17+7)*state for i in range(b)]
        lens_c=[k-(i*31+47)*state for i in range(b)]
        if state and b>=2:
            lens_o[0]=lens_c[0]=0
            lens_o[-1]=span//2; lens_c[-1]=span+7
        ol.copy_(torch.tensor(lens_o,dtype=torch.int32));cl.copy_(torch.tensor(lens_c,dtype=torch.int32))
        pat=torch.randint(k,(13,2048),dtype=torch.int32)
        pat[:,:11]=torch.tensor([0,128,256,384,384,2048,2064,k-254,k-1,-7,k+1])
        pat[1,0]=-1;pat[2,11]=-1
        if state: pat[3,257]=-1
        idx.copy_(pat.to(device).repeat((n+12)//13,1)[:n]); ix=pat[[i%13 for i in query_rows]]
        ye,le=attention(*args)
        if graph is None:
            torch.npu.synchronize();graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph): yg,lg=attention(*args)
        graph.replay();torch.npu.synchronize()
        sample=yg.index_select(0,picks).cpu(); l=lg.index_select(1,picks).cpu()
        assert torch.equal(sample,ye.index_select(0,picks).cpu()) and torch.equal(l,le.index_select(1,picks).cpu())
        if span==1024: assert torch.equal(ye,yg) and torch.equal(le,lg)
        def ends(lengths): return torch.tensor([max(0,lengths[t//span]+t%span-span+1) for t in query_rows],dtype=torch.int32)
        kw=dict(ori_kv=ori[1],cmp_kv=cmp[1],ori_block_table=refs[0][seq],cmp_block_table=refs[1][seq],
                cmp_sparse_indices=ix,seqused_ori_kv=ends(lens_o),seqused_cmp_kv=ends(lens_c),
                seqused_q=torch.ones(len(seq),dtype=torch.int32),return_softmax_lse=True)
        ys,ls=golden(qa,**kw);yf,lf=golden(qa,**kw,fp64=True)
        def rel(v):
            v=v.double().flatten(1);return ((sample.double().flatten(1)-v).norm(dim=1)/v.norm(dim=1).clamp_min(1e-12)).max().item()
        same,f64=rel(ys),rel(yf);lse=(l-ls).abs().max().item()
        if state: assert not torch.equal(previous,sample)
        previous=sample
        assert same<.012 and f64<.014 and lse<.0001,(same,f64,lse)
        print(json.dumps(dict(status='PASS',case=[b,span,k],replay=state,rows=len(seq),max_row_l2_same=same,
                              max_row_l2_fp64=f64,lse_abs=lse,full_eager_graph_bitwise=span==1024,dtype=str(dtype))),flush=True)
        del ye,le

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('card',type=int);ap.add_argument('case',nargs=3,type=int);ap.add_argument('--fp8',action='store_true');a=ap.parse_args()
    dev=f'npu:{a.card}';torch.npu.set_device(dev);torch.npu.set_compile_mode(jit_compile=False);torch.set_num_threads(3);torch.manual_seed(1251)
    with torch.inference_mode(): test(*a.case,dev,torch.float8_e4m3fn if a.fp8 else torch.uint8)
