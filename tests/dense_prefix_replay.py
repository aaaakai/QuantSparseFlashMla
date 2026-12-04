"""Check exact dense-prefix detection, its fallback, and changes after ACL Graph capture."""
import argparse
import json

import torch
import torch_npu

from csa_golden import page_planes, run as golden
from qsmla_model_graph import attention
from validate_csa import pool


@torch.inference_mode()
def verify(card, pages):
    device = f'npu:{card}'
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    torch.manual_seed(10823 + pages)
    batch, span = 6, 6
    total, capacity = batch * span, pages * 128
    q = torch.randn(total, 64, 576, dtype=torch.bfloat16)
    ori, cmp = pool(pages), pool(pages)
    ot, ct = [torch.stack([torch.randperm(pages, dtype=torch.int32) for _ in range(batch)]) for _ in range(2)]
    ol, cl = [torch.full((batch,), capacity, dtype=torch.int32) for _ in range(2)]
    ids = torch.full((total, 2048), -1, dtype=torch.int32)
    for row in range(total):
        end = capacity - span + row % span + 1
        ids[row, :end] = torch.randperm(end, dtype=torch.int32)
    inputs = [x.to(device) for x in (q, ori, cmp, ot, ct, ids, ol, cl)]
    attention(*inputs, True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, lse = attention(*inputs, True)
    for stage in ('permutation', 'duplicates-and-termination', 'invalid-pages-and-empty', 'large-scores'):
        if stage == 'duplicates-and-termination':
            ids[::4, 1] = ids[::4, 0]
            ids[1::4, 63] = -1
            ids[2::4, 1] = -2
            ids[3::4, 129] = capacity + 13
            ids[5, 2:17] = ids[5, 0].item()
            inputs[5].copy_(ids)
        if stage == 'invalid-pages-and-empty':
            ct[0, :2] = torch.tensor([-1, pages])
            ct[1, 0] = ct[1, 1]
            ol[2] = cl[2] = 0
            cl[3] -= 131
            for i, v in ((4, ct), (6, ol), (7, cl)):
                inputs[i].copy_(v)
            page_planes(cmp)[1][:, :, ::2].fill_(128)
            inputs[2].copy_(cmp)
        if stage == 'large-scores':
            q[::4] *= 40
            inputs[0].copy_(q)
        graph.replay()
        ey, el = attention(*inputs, True)
        torch.npu.synchronize()
        assert torch.equal(ey, y) and torch.equal(el, lse), stage
        args = dict(ori_kv=ori, cmp_kv=cmp, ori_block_table=ot, cmp_block_table=ct,
                    cmp_sparse_indices=ids, seqused_ori_kv=ol, seqused_cmp_kv=cl,
                    seqused_q=torch.full((batch,), span), return_softmax_lse=True)
        errors = []
        for fp64 in (False, True):
            gy, gl = golden(q, fp64=fp64, **args)
            ref = gy.double().flatten(1)
            relative = (ey.cpu().double().flatten(1) - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1.e-8)
            errors.append(relative.max().item())
            if not fp64:
                lse_error = (el.cpu() - gl).abs().max().item()
        print(json.dumps(dict(pages=pages, stage=stage, rows=total, same_l2=errors[0], fp64_l2=errors[1],
                              lse_max_abs=lse_error, graph_eager_bitwise=True)), flush=True)
        assert errors[0] < .012 and errors[1] < (.07 if stage == 'large-scores' else .014)
        assert lse_error < (.001 if stage == 'large-scores' else .0001)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--card', type=int, required=True)
    device_id = parser.parse_args().card
    for width in (8, 16):
        verify(device_id, width)
