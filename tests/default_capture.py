"""Capture each public LSE mode with the default graph context and replay immediately."""
import sys
import torch
import torch_npu
from validate_csa import data
from qsmla_csa_model import attention
card=int(sys.argv[1]);device=f'npu:{card}'
torch.npu.set_device(device);torch.npu.set_compile_mode(jit_compile=False);torch.set_num_threads(2)
with torch.inference_mode():
    q,k=data([6],[1024],[1024],3,cumulative=False)
    keys=('ori_kv','cmp_kv','ori_block_table','cmp_block_table','cmp_sparse_indices','seqused_ori_kv','seqused_cmp_kv')
    ts=(q.to(device),*(k[x].to(device) for x in keys))
    graphs=[]
    for lse in (False,True):
        eager=attention(*ts,lse);torch.npu.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g): outputs=attention(*ts,lse)
        g.replay();torch.npu.synchronize()
        assert all(torch.equal(x.cpu(),y.cpu()) for x,y in zip(eager,outputs))
        graphs.append((g,outputs))
        print('PASS default capture',lse,flush=True)
