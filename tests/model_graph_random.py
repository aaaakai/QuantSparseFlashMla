"""Exercise model spans with random Q/K/V. Check selected rows with two CPU oracles."""
import argparse
import json
import torch
import torch_npu
import csa_golden as gold
from validate_csa import pool, metrics
from qsmla_model_graph import attention


def one(d, s, k):
    b=2
    total=b*s
    ori,cmp=pool(47),pool(47)
    ot,ct=[torch.randint(47,(b,k//128),dtype=torch.int32) for _ in range(2)]
    q=torch.randn((total,64,576),device=d,dtype=torch.bfloat16)
    idx=torch.randint(k,(total,1,2048),device=d,dtype=torch.int32)
    ol,cl=[torch.full((b,),k,device=d,dtype=torch.int32) for _ in range(2)]
    args=(q,ori.to(d),cmp.to(d),ot.to(d),ct.to(d),idx,ol,cl,True)
    attention(*args)
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g):
        y,l=attention(*args)
    for replay in range(2):
        a=[k,k] if not replay else [k-1,k//2]
        c=[k,k] if not replay else [max(0,k-137),k//2+1]
        ol.copy_(torch.tensor(a,dtype=torch.int32))
        cl.copy_(torch.tensor(c,dtype=torch.int32))
        g.replay()
        picks=sorted({j*s+t for j in range(b) for t in (0,s//2,s-1,max(0,min(s-1,s-a[j])),max(0,min(s-1,s-c[j]-1)),max(0,min(s-1,s-k+127)),max(0,min(s-1,s-k+128)),max(0,min(s-1,s-k+255)),max(0,min(s-1,s-k+256)))})
        ix=torch.tensor(picks,device=d)
        # Recast sampled rows as length-one sequences with exactly the original causal bounds.
        seq=[t//s for t in picks]
        lens=lambda v:torch.tensor([max(0,v[t//s]+t%s-s+1) for t in picks],dtype=torch.int32)
        kw=dict(ori_kv=ori,cmp_kv=cmp,ori_block_table=ot[seq],cmp_block_table=ct[seq],
                cmp_sparse_indices=idx.index_select(0,ix).cpu(),seqused_ori_kv=lens(a),seqused_cmp_kv=lens(c),
                seqused_q=torch.ones(len(ix),dtype=torch.int32),return_softmax_lse=True)
        qa=q.index_select(0,ix).cpu()
        ya,la=y.index_select(0,ix).cpu(),l.index_select(1,ix).cpu()
        sy,sl=gold.run(qa,**kw)
        fy,_=gold.run(qa,**kw,fp64=True)
        rs,rf=metrics(ya,sy)[0],metrics(ya,fy)[0]
        ld=(la-sl).abs().max().item()
        assert rs<.012 and rf<.014 and ld<.0001,(s,k,rs,rf,ld)
        print(json.dumps(dict(status='PASS',case=[b,s,k],replay=replay,rows=picks,same_rel=rs,fp64_rel=rf,lse_abs=ld)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('card',type=int);a=p.parse_args()
    d=f'npu:{a.card}';torch.npu.set_device(d);torch.set_num_threads(2);torch.manual_seed(413)
    torch.npu.set_compile_mode(jit_compile=False)
    with torch.inference_mode(),torch.npu.stream(torch.npu.Stream(device=d)):
        for s,k in [(6,1048576),(1024,1024),(1024,10240),(4096,1024),(8192,102400)]:
            one(d,s,k)
