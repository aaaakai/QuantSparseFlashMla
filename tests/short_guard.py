"""Short Prefill checks across the score guard and the source descriptor stride."""
import argparse
import json
import torch
import torch_npu
import qsmla
from qsmla_csa_model import attention
from validate_csa import data, metrics
import csa_golden as gold


def run(card):
    d = f'npu:{card}'
    torch.npu.set_device(d)
    torch.set_num_threads(2)
    torch.manual_seed(20261202)
    s = 1024
    q, kw = data([s], [s], [s], 3)
    kw['ori_block_table'][0,2] = -1
    kw['cmp_block_table'][0,5] = len(kw['cmp_kv'])
    ids = kw['cmp_sparse_indices']
    ids[::5,0,8] = -1
    ids[1::5,0,31] = s+5
    ids[2::5,0,11] = -7
    ids[3::5,0,19] = ids[3::5,0,20]
    args = {k:v.to(d) if isinstance(v,torch.Tensor) else v for k,v in kw.items()}
    qd = q.to(d)
    ts = (qd, *(args[k] for k in ('ori_kv','cmp_kv','ori_block_table','cmp_block_table',
                                   'cmp_sparse_indices','seqused_ori_kv','seqused_cmp_kv')))
    def op():
        return attention(*ts, True)
    op()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        gy,gl = op()
    picks = sorted({0,1,31,32,33,126,127,128,129,254,255,256,257,511,512,1023})
    ix = torch.tensor(picks,device=d)
    for change in ('initial','large_scores','empty','restored'):
        if change == 'large_scores':
            q[::2].mul_(50)
        elif change == 'empty':
            kw['seqused_ori_kv'].zero_()
            kw['seqused_cmp_kv'].zero_()
        elif change == 'restored':
            kw['seqused_ori_kv'].fill_(511)
            kw['seqused_cmp_kv'].fill_(901)
        qd.copy_(q)
        for k in ('seqused_ori_kv','seqused_cmp_kv'):
            args[k].copy_(kw[k])
        g.replay()
        ey,el = qsmla.run(qd,**args,return_softmax_lse=True)
        # Compare the complete materialized tensors with the CPU bitwise equality op.
        assert torch.equal(gy.cpu(),ey.cpu()) and torch.equal(gl.cpu(),el.cpu()), change
        y,l=gy.index_select(0,ix).cpu(),gl.index_select(1,ix).cpu()
        same,sl=gold.run(q,**kw,rows=picks,return_softmax_lse=True)
        high,_=gold.run(q,**kw,rows=picks,return_softmax_lse=True,fp64=True)
        rs,rf=metrics(y,same)[0],metrics(y,high)[0]
        ld=(l-sl).abs().max().item()
        assert rs<.012 and rf<(.07 if change in ('large_scores','restored') else .014) and ld<.001,(change,rs,rf,ld)
        print(json.dumps(dict(status='PASS',change=change,same_rel=rs,fp64_rel=rf,lse_abs=ld,
                              max_reference_lse=sl.max().item(),bitwise_equal=True,sampled_rows=picks)),flush=True)

if __name__=='__main__':
    import faulthandler
    faulthandler.dump_traceback_later(90, repeat=True)
    p=argparse.ArgumentParser()
    p.add_argument('card',type=int)
    torch.npu.set_compile_mode(jit_compile=False)
    with torch.inference_mode():
        run(p.parse_args().card)
