"""Run whole model calls on one NPU stream for msprof PipeUtilization."""
import argparse
import math

import torch
import torch_npu
from cann_comparison.bench import case_indices
from qsmla_model_graph import attention
from validate_csa import pool


def make_inputs(case, device):
    b, s, k = case
    torch.manual_seed(817)
    q_cpu = torch.randn(67, 64, 576, dtype=torch.bfloat16)
    q = q_cpu.to(device).repeat(math.ceil(b*s/67), 1, 1)[:b*s]
    pages = b * ((k + 127) // 128)
    pools = []
    for _ in range(2):
        pools.append(pool(16).to(device).repeat(math.ceil(pages/16),1,1,1)[:pages])
    ids, ot, ct, pairs = case_indices(b, s, k)
    ot, ct, ids = [torch.as_tensor(x, device=device) for x in (ot, ct, ids.reshape(b*s, 2048))]
    ol = torch.full((b,), k, dtype=torch.int32, device=device)
    return (q, *pools, ot, ct, ids, ol, ol.clone()), pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--case', nargs=3, type=int, metavar=('B', 'S1', 'S2'), required=True)
    args = parser.parse_args()
    b, s, k = args.case
    if not (1 <= b <= 20 and 6 <= s <= 8192 and 1 <= k <= 1048576):
        parser.error('Expected B=1..20, S1=6..8192, S2=1..1048576')
    device = f'npu:{args.device}'
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    with torch.inference_mode():
        tensors, pairs = make_inputs(args.case, device)
        torch.npu.synchronize()
        with torch.npu.stream(torch.npu.Stream(device=device)):
            for _ in range(7):
                y, _lse = attention(*tensors)
                torch.npu.synchronize()
    print(f'case={args.case}, valid_pairs={pairs}, calls=7')
