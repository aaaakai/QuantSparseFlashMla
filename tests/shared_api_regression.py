"""Verify model entry points, custom scale, and ragged offsets with the same total rows."""
import argparse
import json
import torch
import torch_npu
import qsmla
from qsmla_aclgraph import StaticCSA
from qsmla_csa_model import attention
import csa_golden as gold
from validate_csa import data, metrics


def check(card):
    device = f'npu:{card}'
    torch.npu.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(9127)
    q, kwargs = data([6, 6], [253, 136], [187, 257], 3, edge=True)
    kwargs['cmp_block_table'][0, 0] = -1
    kwargs['ori_block_table'][1, 1] = len(kwargs['ori_kv'])
    kd = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
    qd = q.to(device)
    keys = ('ori_kv', 'cmp_kv', 'ori_block_table', 'cmp_block_table', 'cmp_sparse_indices')
    static_args = {k: kd[k] for k in keys}
    tensor_args = (qd, *(kd[k] for k in keys), kd['seqused_ori_kv'], kd['seqused_cmp_kv'])
    for scale in (None, 0.125):
        ref, ref_lse = gold.run(q, **kwargs, softmax_scale=scale, return_softmax_lse=True)
        high, _ = gold.run(q, **kwargs, softmax_scale=scale, return_softmax_lse=True, fp64=True)
        public = qsmla.run(qd, **kd, softmax_scale=scale, return_softmax_lse=True)
        qlens = dict(kd)
        del qlens['cu_seqlens_q']
        by_length = qsmla.run(qd, **qlens, seqused_q=kd['cu_seqlens_q'].diff(),
                              softmax_scale=scale, return_softmax_lse=True)
        plan = StaticCSA(qd, **static_args, q_offsets=[0,6,12], ori_lengths=[253,136],
                         cmp_lengths=[187,257], softmax_scale=scale, return_softmax_lse=True).capture()
        assert plan.operator is attention
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replay = attention(*tensor_args, True, scale)
        graph.replay()
        for version, result in [('lengths',by_length),('static',plan.replay()),('native',replay)]:
            assert all(torch.equal(x,y) for x,y in zip(result,public)), (scale,version)
        same, ideal = (metrics(public[0].cpu(), y)[0] for y in (ref,high))
        lerr = (public[1].cpu()-ref_lse).abs().max().item()
        assert same < .012 and ideal < .014 and lerr < .0001, (same,ideal,lerr)
        print(json.dumps(dict(status='PASS', scale=scale, same_rel=same, fp64_rel=ideal,
                              lse_abs=lerr, identical=['cu','lengths','static','native'])),flush=True)
    # Total = B*6 here too. A nonuniform partition must retain its original semantics.
    ragged = dict(kwargs, cu_seqlens_q=torch.tensor([0,2,12],dtype=torch.int32))
    kd['cu_seqlens_q'] = ragged['cu_seqlens_q'].to(device)
    y,l = qsmla.run(qd,**kd,return_softmax_lse=True)
    z, zl = gold.run(q,**ragged,return_softmax_lse=True)
    same, lerr = metrics(y.cpu(),z)[0], (l.cpu()-zl).abs().max().item()
    assert same < .012 and lerr < .0001,(same,lerr)
    print(json.dumps(dict(status='PASS',offsets=[0,2,12],same_rel=same,lse_abs=lerr)),flush=True)

    # Dividing T by B would give a valid but wrong uniform span of 1027.
    torch.manual_seed(20261205)
    q, kwargs = data([1021, 1033], [1019, 10243], [1027, 10149], mask=3)
    picks = [0, 1, 2, 127, 128, 511, 1019, 1020, 1021, 1022, 1537, 2052, 2053]
    npu_args = {k: v.to(device) if torch.is_tensor(v) else v for k, v in kwargs.items()}
    qd = q.to(device)
    y, lse = qsmla.run(qd, **npu_args, return_softmax_lse=True)
    del npu_args['cu_seqlens_q']
    npu_args['seqused_q'] = torch.tensor([1021, 1033], dtype=torch.int32, device=device)
    other_y, other_lse = qsmla.run(qd, **npu_args, return_softmax_lse=True)
    assert torch.equal(y, other_y) and torch.equal(lse, other_lse)
    selected = torch.tensor(picks, device=device)
    actual_y, actual_lse = y.index_select(0, selected).cpu(), lse.index_select(1, selected).cpu()
    errors = {}
    for fp64, name, limit in ((False, 'same', .012), (True, 'fp64', .014)):
        gy, gl = gold.run(q, **kwargs, rows=picks, fp64=fp64, return_softmax_lse=True)
        rel, _ = metrics(actual_y, gy)
        lse_error = (actual_lse.double() - gl.double()).abs().max().item()
        assert rel < limit and lse_error < .0001, (name, rel, lse_error)
        errors[name+'_y_l2'], errors[name+'_lse_abs'] = rel, lse_error
    print(json.dumps(dict(status='PASS', q=[1021,1033], ori=[1019,10243], cmp=[1027,10149],
                          golden_rows=picks, length_forms_bitwise=True, **errors)), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('card',type=int)
    torch.npu.set_compile_mode(jit_compile=False)
    with torch.inference_mode():
        check(parser.parse_args().card)
