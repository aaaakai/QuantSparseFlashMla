"""Check the mode-2 byte contract independently, then optionally compare two real NPU operators."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import torch

import csa_golden as gold


def fixture(pages, salt):
    # Adjacent groups always differ, including on both sides of a physical page boundary.
    p = torch.arange(pages)[:, None, None]
    t = torch.arange(128)[None, :, None]
    d = torch.arange(512)[None, None, :]
    g = torch.arange(8)[None, None, :]
    e = ((3 * p + t + g + salt) % 5) - 3
    values = (((p + t * 3 + d + salt) % 9) - 4).float() / 2
    rope = (((p + t + 3 * d[..., :64] + 2 * salt) % 13) - 6).bfloat16() / 4
    expected = torch.cat((values * (2.0 ** e).repeat_interleave(64, -1), rope.float()), dim=-1)
    packed = torch.empty((pages, 128 * 648), dtype=torch.uint8)
    # Write by the CANN byte offsets directly, independently of the repository packer.
    for lane in range(128):
        start = 640 * lane
        packed[:, start:start+512] = values[:, lane].to(torch.float8_e4m3fn).view(torch.uint8)
        packed[:, start+512:start+640] = rope[:, lane].contiguous().view(torch.uint8)
        off = 128 * 640 + 8 * lane
        packed[:, off:off+8] = (e[:, lane] + 127).byte()
    packed = packed.view(pages, 128, 1, 648)
    assert torch.equal(packed, gold.pack_pages(values.to(torch.float8_e4m3fn), rope, (e + 127).byte()))
    return packed, expected


def cpu_check():
    for salt in (0, 2):
        pool, want = fixture(3, salt)
        table = torch.tensor([2, 0, 1], dtype=torch.int32)
        tokens = torch.tensor([0, 1, 126, 127, 128, 129, 255, 256, 383, 128])
        for fp64 in (False, True):
            torch.testing.assert_close(gold.decode_records(pool, fp64).reshape_as(want), want,
                                       rtol=0, atol=0, check_dtype=False)
            torch.testing.assert_close(gold._read(pool, table, tokens.tolist(), fp64),
                                       want[table[tokens//128], tokens%128], rtol=0, atol=0, check_dtype=False)
        # A same-shape interleaved page must fail this witness, even with identical logical inputs.
        payload, codes = gold.page_planes(pool)
        interleaved = torch.cat((payload, codes), -1).reshape_as(pool)
        assert not torch.equal(gold.decode_records(interleaved), want.flatten(0, 1))
    ones = torch.ones((1,128,512)).to(torch.float8_e4m3fn)
    codes = torch.arange(256).repeat(4).byte().reshape(1,128,8)
    special = gold.pack_pages(ones, torch.zeros((1,128,64), dtype=torch.bfloat16), codes)
    y = gold.decode_records(special, True)[:, :512:64].flatten()[:256]
    torch.testing.assert_close(y[:255], torch.exp2(torch.arange(-127,128, dtype=torch.float64)), rtol=0, atol=0)
    assert y[255].isnan()
    print('CPU PASS: 2 pools, permuted pages, all 256 E8M0 codes, interleaved negative control', flush=True)


def cann_call(q, ori, cmp, ids, ot, ct_, lens, comparison, from_host):
    b, n, k = 1, len(q), int(lens.item())
    ptr = ct.c_void_p
    meta = torch.empty(2048, device=q.device, dtype=torch.int32)
    cu = torch.tensor([0,n], device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float('nan'))
    lse = torch.empty(1, device=q.device, dtype=torch.float32)
    workspace = torch.empty(512 << 20, device=q.device, dtype=torch.uint8)
    sinks = torch.full((64,), -float('inf'), device=q.device)
    call = ct.CDLL(str(comparison / 'bridge.so')).run_csa
    call.argtypes = [ct.POINTER(ptr), ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_uint64, ct.c_int]
    call.restype = ct.c_int
    if from_host:
        from bench import metadata_builder
        metadata_builder(comparison, True)(cu, lens, meta, workspace, b, n, k)
    args = (q,ori,cmp,ids,ot,ct_,cu,lens,meta,out,lse,workspace,sinks)
    addresses = (ptr * len(args))(*(x.data_ptr() for x in args))
    # Drain PyTorch host-queued tensor initializers before a direct ACLNN launch.
    torch.npu.synchronize()
    assert call(addresses, torch.npu.current_stream(q.device).npu_stream, b, n, k, workspace.numel(), int(not from_host)) == 0
    torch.npu.synchronize()
    assert torch.isfinite(out).all().item(), "AscendC did not write finite output to every row"
    return out


def device_check(card, comparison, from_host=False):
    import sys
    import torch_npu
    from qsmla_model_graph import attention
    sys.path.insert(0, str(comparison))
    from bench import adapt_cache

    torch.npu.set_device(card)
    device = torch.device('npu', card)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(3157)
    k = 4096
    ori, od = fixture(k//128, 0)
    cmp, cd = fixture(k//128, 2)
    co, cod = adapt_cache(ori)
    cc, ccd = adapt_cache(cmp)
    for model, cann, expected, projected in ((ori,co,od,cod), (cmp,cc,cd,ccd)):
        data, scales = gold.page_planes(model)
        raw = cann.flatten(1)
        payload = raw[:, :128*576].reshape(-1,128,576)
        meta = raw[:, 128*576:].reshape(-1,128,8)
        assert torch.equal(payload[...,:448], data[...,:448]) and torch.equal(payload[...,448:], data[...,512:])
        assert torch.equal(meta[...,:7], scales[...,:7]) and not meta[...,7].any()
        assert torch.equal(torch.cat((expected[...,:448],expected[...,512:]),-1), projected)
    ot, ct_ = (torch.randperm(k//128, dtype=torch.int32)[None, :] for _ in range(2))
    lens = torch.tensor([k], dtype=torch.int32)
    for n in (6, 1024):
        q = (torch.randn(n,64,576) * .25).bfloat16()
        q[...,448:512] = 0  # drop only the eight-group model's extra NoPE dot-product term
        visible = k-n+1+torch.arange(n)[:,None]
        ids = ((torch.arange(2048)*2053 + 23*torch.arange(n)[:,None]) % visible).int().unsqueeze(1)
        args = tuple(x.to(device) for x in (q,ori,cmp,ot,ct_,ids,lens,lens))
        y, lse = attention(*args, True)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            gy, gl = attention(*args, True)
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(y,gy) and torch.equal(lse,gl)
        cy = cann_call(torch.cat((q[...,:448],q[...,512:]),-1).to(device), co.to(device),cc.to(device),
                       args[5],args[3],args[4],args[6],comparison,from_host)
        rows = sorted({0,1,n//2,n-1})
        ga = dict(ori_kv=ori, cmp_kv=cmp, ori_block_table=ot, cmp_block_table=ct_, cmp_sparse_indices=ids,
                  seqused_ori_kv=lens, seqused_cmp_kv=lens, seqused_q=torch.tensor([n]), rows=rows, return_softmax_lse=True)
        same, sl = gold.run(q, **ga)
        high, _ = gold.run(q, **ga, fp64=True)
        def row_l2(actual, ref):
            a, r = actual.double().flatten(1), ref.double().flatten(1)
            return float(((a-r).norm(dim=1)/r.norm(dim=1).clamp_min(1.e-8)).max())
        ym = y[rows].cpu()
        rel = row_l2(ym,same)
        ideal = row_l2(ym,high)
        ld = float((lse[0,rows].cpu()-sl[0]).abs().max())
        shared = row_l2(y[...,:448].cpu(), cy[...,:448].cpu())
        if shared >= .014:
            print("CANN comparison diagnostics", n, [(i,float(y[i,:,:448].float().norm()),
                  float(cy[i,:,:448].float().norm())) for i in rows], flush=True)
        assert rel < .012 and ideal < .014 and ld < .0001 and shared < .014, (n,rel,ideal,ld,shared)
        print(json.dumps(dict(B=1,S1=n,S2=k,rows=rows,graph_bitwise=True,same_l2=rel,fp64_l2=ideal,
                              lse_abs=ld,ascendc_shared_448_all_rows_l2=shared)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--card', type=int, help='also check eager, captured replay and CANN 9.3 on this NPU')
    parser.add_argument('--comparison', type=Path, default=Path(__file__).resolve().parents[1]/'benchmarks/cann_comparison')
    parser.add_argument('--host-meta', action='store_true', help='use the matching ops-transformer source metadata')
    args = parser.parse_args()
    torch.set_num_threads(3)
    cpu_check()
    if args.card is not None:
        device_check(args.card, args.comparison.resolve(), args.host_meta)
