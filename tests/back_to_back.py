import sys
import faulthandler
import torch
import torch_npu
from validate_csa import data
from qsmla_csa_model import attention
card=int(sys.argv[1]);dev=f'npu:{card}';torch.set_num_threads(2);torch.npu.set_device(dev);torch.npu.set_compile_mode(jit_compile=False)
faulthandler.dump_traceback_later(40)
with torch.inference_mode():
    q,kw=data([6],[1024],[1024],3,cumulative=False)
    ids=kw['cmp_sparse_indices'];ids[::5,8]=-1;ids[1::5,31]=1201;ids[2::5,11]=-7;ids[3::5,19]=ids[3::5,20]
    kw['ori_block_table'][0,-2]=-1;kw['cmp_block_table'][0,5]=len(kw['cmp_kv'])
    ts=(q.to(dev),*(kw[k].to(dev) for k in ('ori_kv','cmp_kv','ori_block_table','cmp_block_table','cmp_sparse_indices','seqused_ori_kv','seqused_cmp_kv')))
    for lse in (False,True):attention(*ts,lse)
    graphs=[]
    for lse in (False,True):
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g): outputs=attention(*ts,lse)
        graphs.append((g,outputs));print('captured',lse,flush=True)
    for lse,(g,outputs) in zip((False,True),graphs):
        g.replay();e=attention(*ts,lse);torch.npu.synchronize()
        assert all(torch.equal(x.cpu(),y.cpu()) for x,y in zip(e,outputs))
        print('PASS',lse,flush=True)
