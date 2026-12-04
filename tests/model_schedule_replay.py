import argparse
import json
import torch
import torch_npu
from csa_golden import run as golden, page_planes
from qsmla_model_graph import attention
from validate_csa import pool

@torch.inference_mode()
def check(card, schedule):
    device = f'npu:{card}'
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    torch.manual_seed(7319)
    # Keep a small CPU pattern bank but allocate real, independent physical NPU pages.
    # The reference translates valid physical page numbers back to their pattern IDs.
    b,span,ow,cw,pp = {
        'mapped': (2,1024,257,801,2100),
        'short': (2,1024,8,8,47),
        'raw': (1,1024,8192,8192,8192),
        'decode': (4,6,800,800,3200),
        'decode_scale': (8,6,800,800,6400),
        'decode_banded': (11,6,8192,8192,90112),
        'raw_multi': (9,1024,8192,8192,73728),
    }[schedule]
    cpu = [pool(47),pool(47)]
    q = torch.randn(27,64,576,dtype=torch.bfloat16).repeat((b*span+26)//27,1,1)[:b*span]
    ids = torch.randint(0,cw*128,(b*span,2048),dtype=torch.int32)
    olen = torch.tensor([ow*128-37-117*(i%2) for i in range(b)],dtype=torch.int32)
    clen = torch.tensor([cw*128-117-217*(i%2) for i in range(b)],dtype=torch.int32)
    tables = [torch.randint(0,pp,(b,width),dtype=torch.int32) for width in (ow,cw)]
    # Use fixed rows for values from the duplicated page, invalid pages, holes,
    # repeated tokens, a non-page-aligned ORI tail and a genuinely empty query.
    tables[0][0,-3:] = torch.tensor([-1,pp,7])
    if b>1: tables[0][1,-3:] = torch.tensor([5,5,-1])
    tables[1][:,:4] = torch.tensor([[-1,pp,9,9] if i%2==0 else [4,4,pp,-1] for i in range(b)])
    ids[:,:6] = torch.tensor([0,128,256,384,256,-2],dtype=torch.int32)
    picks=sorted(set(t for i in range(b) for x in (0,1,5,127,255,511,512,span-1) if 0<=x<span for t in (i*span+x,)))
    for row in picks[::3]: ids[row,41]=-1
    gpu_pools = [v.to(device).repeat((pp+46)//47,1,1,1)[:pp] for v in cpu]
    tensors = [q.to(device),*gpu_pools,*(u.to(device) for u in (*tables,ids,olen,clen))]
    def invoke(): return attention(*tensors,True)
    invoke(); torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph): y,lse=invoke()
    for stage in ('initial','page-table-and-length','scale-only','large-scores'):
        if stage=='page-table-and-length':
            for table,td in zip(tables,tensors[3:5]):
                table[0].copy_(table[-1].flip((0,)).clone()); td.copy_(table)
            if b>1: olen[-1]=0; clen[-1]=0
            else: olen[0]-=111; clen[0]-=29
            tensors[6].copy_(olen); tensors[7].copy_(clen)
        if stage=='scale-only':
            for x,dev in zip(cpu,tensors[1:3]):
                scale=page_planes(x)[1]; scale[:, :, 1::2].fill_(128)
                page_planes(dev)[1][:, :, 1::2].fill_(128)
        if stage=='large-scores':
            for row in picks[:4]: q[row].mul_(45)
            tensors[0].copy_(q)
        graph.replay(); ey,el=invoke(); torch.npu.synchronize()
        pick=torch.tensor(picks,device=device)
        actual=y.index_select(0,pick).cpu().float(); actual_l=lse.index_select(1,pick).cpu()
        assert torch.equal(ey,y) and torch.equal(el,lse),stage
        rt=[torch.where((t>=0)&(t<pp),t.remainder(47),-1) for t in tables]
        kw=dict(ori_kv=cpu[0],cmp_kv=cpu[1],ori_block_table=rt[0],cmp_block_table=rt[1],cmp_sparse_indices=ids,seqused_ori_kv=olen,seqused_cmp_kv=clen,seqused_q=torch.full((b,),span),rows=picks,return_softmax_lse=True)
        errors=[]
        for fp64 in (False,True):
            ry,rl=golden(q,fp64=fp64,**kw); ref=ry.double().flatten(1)
            err=((actual.double().flatten(1)-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-8)).max().item(); errors.append(err)
            if not fp64: lse_err=(actual_l-rl).abs().max().item()
        print(json.dumps(dict(schedule=schedule,stage=stage,rows_checked=picks,graph_eager_bitwise=True,same_l2=errors[0],fp64_l2=errors[1],lse_max_abs=lse_err)),flush=True)
        assert errors[0]<.012 and errors[1] < (.07 if stage=='large-scores' else .014) and lse_err < (.001 if stage=='large-scores' else .0001),stage

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--card',type=int,required=True);parser.add_argument('--schedule',choices=['mapped','short','raw','raw_multi','decode','decode_scale','decode_banded'],required=True);args=parser.parse_args();check(args.card,args.schedule)
