"""Replay one captured model call after modifying each public KV plane in place."""
import argparse
import json

import torch
import torch_npu

from csa_golden import pack_pages, page_planes
from qsmla_model_graph import attention


@torch.inference_mode()
def check(card):
    torch.npu.set_device(card)
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device('npu', card)
    n, topk, window = 1024, 2048, 128
    # One physical page may be referenced by several logical pages.
    cache = pack_pages(torch.ones(1, 128, 512).to(torch.float8_e4m3fn),
                       torch.zeros(1, 128, 64).bfloat16(),
                       torch.full((1, 128, 8), 127, dtype=torch.uint8))
    q = torch.zeros(n, 64, 576, dtype=torch.bfloat16, device=device)
    ori, cmp = cache.to(device), cache.clone().to(device)
    table = torch.zeros(1, 32, dtype=torch.int32, device=device)
    ids = torch.arange(topk, dtype=torch.int32, device=device).expand(n, -1).contiguous()
    length = torch.tensor([4096], dtype=torch.int32, device=device)
    args = (q, ori, cmp, table, table, ids, length, length, True)
    attention(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, lse = attention(*args)

    def replay(stage, ori_values, cmp_values):
        graph.replay()
        eager, eager_lse = attention(*args)
        torch.npu.synchronize()
        expected = ((ori_values * window + cmp_values * topk) / (window + topk)).bfloat16()
        assert torch.equal(y, eager) and torch.equal(lse, eager_lse), stage
        target = expected.repeat_interleave(64).to(device)
        max_error = (y.float() - target.float()).abs().max().item()
        assert max_error <= 0.03125, (stage, max_error)
        return {"stage": stage, "max_abs": max_error, "graph_bitwise": True}

    ones = torch.ones(8)
    checks = [replay('initial', ones, ones)]
    for pool, value in [(ori, 5.), (cmp, 2.)]:
        payload, _ = page_planes(pool)
        byte = int(torch.tensor(value).to(torch.float8_e4m3fn).view(torch.uint8))
        payload[..., :512].fill_(byte)
    checks.append(replay('payload-only', 5 * ones, 2 * ones))
    for pool, codes in [(ori, [125, 126] * 4), (cmp, [126, 128] * 4)]:
        _, scale_bytes = page_planes(pool)
        scale_bytes.copy_(torch.tensor(codes, dtype=torch.uint8, device=device).expand_as(scale_bytes))
    checks.append(replay('scales-only', 5 * torch.tensor([.25,.5] * 4), 2 * torch.tensor([.5,2.] * 4)))
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--card', type=int, required=True)
    check(parser.parse_args().card)
