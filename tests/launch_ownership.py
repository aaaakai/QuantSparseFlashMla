"""Guard against caching input/output addresses or sharing scratch across live streams."""
import argparse
import json

import torch
import torch_npu
import csa_golden
from qsmla_csa_model import attention
from validate_csa import data, metrics


def test(card):
    d=f'npu:{card}'
    torch.npu.set_device(d)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    torch.manual_seed(12304)
    streams=[torch.npu.Stream(device=d),torch.npu.Stream(device=d)]
    baseline=torch.npu.current_stream(d)
    keys=('ori_kv','cmp_kv','ori_block_table','cmp_block_table','cmp_sparse_indices','seqused_ori_kv','seqused_cmp_kv')
    cases=[]
    for i in range(2):
        q, kw=data([6,6],[251-i*13,191],[175,187+i*47],3,edge=True)
        args=[]
        for src in (q,*(kw[k] for k in keys)):
            # Storage base and tensor.data_ptr() must differ on every input.
            storage=torch.empty((src.numel()+1024,),dtype=src.dtype,device=d)
            offset=512+i*512
            v=storage[offset:offset+src.numel()].view(src.shape);v.copy_(src)
            assert v.data_ptr()!=storage.data_ptr()
            args.append(v)
        ref=csa_golden.run(q,**kw,return_softmax_lse=True)
        high=csa_golden.run(q,**kw,return_softmax_lse=True,fp64=True)[0]
        cases.append((args,*ref,high))
    for st in streams: st.wait_stream(baseline)
    live=[]
    for _ in range(6):
        for index,st in enumerate(streams):
            with torch.npu.stream(st): live.append((index,attention(*cases[index][0],True)))
    for st in streams: st.synchronize()
    for n in (0,1): assert len({res[n].data_ptr() for i,res in live})==len(live)
    errors=[]
    for i,(y,lse) in live:
        _,ref,ls,high=cases[i]
        yc=y.cpu()
        e=metrics(yc,ref)[0],metrics(yc,high)[0],(lse.cpu()-ls).abs().max().item()
        assert e[0]<.012 and e[1]<.014 and e[2]<.0001,e
        errors.append(e)
    print(json.dumps(dict(status='PASS',streams=2,distinct_live_outputs=len(live),offset_views=True,
        worst_same_l2=max(x[0] for x in errors),worst_fp64_l2=max(x[1] for x in errors),max_lse=max(x[2] for x in errors))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('card',type=int)
    with torch.inference_mode(): test(p.parse_args().card)
