"""Run a six-query CSA Decode step through eager and native ACL Graph."""
import argparse

import torch
import torch_npu
from qsmla_model_graph import attention
from csa_golden import pack_pages


def packed_kv(pages, device):
    # A 128-token payload plane followed by eight E8M0 bytes per token.
    nope = torch.randn(pages, 128, 512).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64).bfloat16()
    codes = torch.randint(124, 129, (pages, 128, 8), dtype=torch.uint8)
    return pack_pages(nope, rope, codes).to(device)


@torch.inference_mode()
def main(card):
    device = f'npu:{card}'
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(817)
    q = torch.randn(6, 64, 576, dtype=torch.bfloat16, device=device)
    ori_kv, cmp_kv = (packed_kv(8, device) for _ in range(2))
    table = torch.arange(8, dtype=torch.int32, device=device).reshape(1, 8)
    idx = torch.full((6, 2048), -1, dtype=torch.int32, device=device)
    idx[:, :128] = torch.arange(128, dtype=torch.int32, device=device)
    ori_len = torch.tensor([1024], dtype=torch.int32, device=device)
    cmp_len = ori_len.clone()
    args = (q, ori_kv, cmp_kv, table, table, idx, ori_len, cmp_len)

    eager_y, eager_lse = attention(*args, lse=True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_y, graph_lse = attention(*args, lse=True)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(eager_y, graph_y) and torch.equal(eager_lse, graph_lse)
    print(f'eager = ACL Graph, Y {tuple(graph_y.shape)}, LSE {tuple(graph_lse.shape)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    main(parser.parse_args().device)
