"""Profile CANN on the exact shape manifest, page permutations and sparse indices of grid.py."""
import argparse
import ctypes as ct
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu
from validate_csa import pool
from csa_golden import decode_records, page_planes

HERE = Path(__file__).resolve().parent


def metadata_entry(lib):
    fn = lib.prepare_csa_metadata
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 3 + [ct.c_uint64]
    fn.restype = ct.c_int
    return fn


def prepare_metadata(fn, cu, lengths, output, workspace, batch, span, capacity):
    stream = torch.npu.current_stream(cu.device).npu_stream
    rc = fn(cu.data_ptr(), lengths.data_ptr(), output.data_ptr(), workspace.data_ptr(), stream,
            batch, span, capacity, workspace.numel())
    if rc:
        raise RuntimeError(('aclnnMixedQuantSparseFlashMlaMetadata', rc))


def metadata_builder(root, from_host=False):
    """Select the metadata producer paired with the CANN attention binary."""
    if not from_host:
        return partial(prepare_metadata, metadata_entry(ct.CDLL(str(root/'bridge.so'))))
    fn = ct.CDLL(str(root/'host_metadata.so')).metadata
    fn.argtypes = [ct.c_int] * 5 + [ct.c_void_p]
    fn.restype = ct.c_int

    def copy_source_metadata(cu, lengths, output, workspace, batch, span, capacity):
        host = torch.zeros(2048, dtype=torch.int32)
        rc = fn(batch, span, capacity, 32, 64, host.data_ptr())
        if rc:
            raise RuntimeError(('source metadata', rc))
        output.copy_(host)
        torch.npu.current_stream(output.device).synchronize()

    return copy_source_metadata


def adapt_cache(raw=None):
    """Project only D for AscendC. Copy E4M3, BF16 and E8M0 bytes without requantizing."""
    if raw is None:
        raw = pool(16)
    pages = len(raw)
    payload, scales = page_planes(raw)
    features = torch.cat((payload[..., :448], payload[..., 512:640]), dim=-1)
    meta = torch.zeros((pages, 128, 8), dtype=torch.uint8, device=raw.device)
    meta[..., :7] = scales[..., :7]
    packed = torch.cat((features.flatten(1), meta.flatten(1)), dim=-1).view(pages, 128, 1, 584)
    dense = decode_records(raw).view(pages, 128, 576)
    return packed, torch.cat((dense[..., :448], dense[..., 512:]), dim=-1)


def case_indices(b, n, k):
    rng = np.random.default_rng([817, b, n, k])
    ids = np.full((b, n, 2048), -1, np.int32)
    visible = np.maximum(np.arange(k-n+1, k+1), 0)
    counts = visible.clip(0, 2048)
    for seq in range(b):
        for i in range(max(0,n-k), n):
            ids[seq, i, :counts[i]] = rng.choice(int(visible[i]), int(counts[i]), replace=False)
    p = b * ((k + 127) // 128)
    ot, ct_ = (rng.permutation(p).astype(np.int32).reshape(b,-1) for _ in range(2))
    return ids, ot, ct_, b * int((counts + visible.clip(0,128)).sum())


def check_rows(y, q, b, n, k, ids, ot, ct_, od, cd):
    # First/last active rows as well as one masked row when S1 > S2.
    selected = sorted(set((0, max(0, n-k), b*n-1)))
    out = y[selected].float().cpu()
    err = []
    for i,t in enumerate(selected):
        batch,row = divmod(t,n)
        end = max(0, k-n+row+1)
        oi = np.arange(max(0,end-128), end)
        ci = ids[batch,row][ids[batch,row] >= 0]
        keys = torch.cat((od[ot[batch,oi//128]%16, oi%128], cd[ct_[batch,ci//128]%16, ci%128]))
        ref = ((q[t].float() @ keys.T / 24).softmax(-1) @ keys) if len(keys) else torch.zeros_like(out[i])
        delta = (out[i] - ref).norm().item() / max(ref.norm().item(), 1e-8)
        err.append(delta)
    return selected,err


def main():
    args = argparse.ArgumentParser()
    args.add_argument('device', type=int)
    args.add_argument('shard', type=int)
    args.add_argument('output', type=Path)
    args.add_argument('--smoke', action='store_true')
    cache = args.add_mutually_exclusive_group()
    cache.add_argument('--cached-meta', action='store_true', help='cache the official device metadata per fixed shape')
    cache.add_argument('--host-meta', action='store_true', help='use the matching source-built metadata producer')
    opt = args.parse_args()
    device = f'npu:{opt.device}'
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    torch.manual_seed(817)
    cases = [json.loads(s) for s in (HERE.parent/f'run{opt.shard}.jsonl').read_text().splitlines()]
    if opt.smoke:
        cases = [dict(b=1,n=n,k=k,phase=ph,reps=2) for n,k,ph in [(6,4096,'decode'),(1024,1024,'prefill'),(4096,1024,'prefill')]]
    full_q = torch.randn(max(c['b']*c['n'] for c in cases),64,576,dtype=torch.bfloat16)
    q = torch.cat((full_q[..., :448],full_q[..., 512:]), -1).contiguous()
    qdev = q.to(device)
    max_pages = max(c['b'] * ((c['k'] + 127) // 128) for c in cases)
    o,od = adapt_cache()
    c,cd = adapt_cache()
    def tile(x):
        return x.to(device).repeat((max_pages+15)//16,1,1,1)[:max_pages]
    ori,cmp = tile(o),tile(c)
    cap = 512*1024**2
    ws = torch.empty(cap,dtype=torch.uint8,device=device)
    meta = torch.empty(2048,dtype=torch.int32,device=device)
    lse = torch.empty(1,dtype=torch.float32,device=device)
    sinks = torch.full((64,), -float("inf"), device=device)
    run = ct.CDLL(str(HERE/'bridge.so')).run_csa
    run.argtypes = [ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_uint64,ct.c_int]
    run.restype = ct.c_int
    cached = opt.cached_meta or opt.host_meta
    partition = metadata_builder(HERE, opt.host_meta) if cached else None
    stream = torch.npu.current_stream(device).npu_stream
    with opt.output.open('w',buffering=1) as report:
        for case in cases:
            b,n,k = (case[f] for f in ('b','n','k'))
            ids,ot,ct_,pairs = case_indices(b,n,k)
            assert 'pairs' not in case or pairs == case['pairs']
            y = torch.empty_like(qdev[:b*n])
            tensors = [qdev,ori,cmp,*[torch.as_tensor(x,dtype=torch.int32).to(device) for x in (ids,ot,ct_, np.arange(b+1)*n, [k]*b)],meta,y,lse,ws,sinks]
            pointers = (ct.c_void_p * len(tensors))(*(x.data_ptr() for x in tensors))
            torch.npu.synchronize()
            if cached:
                partition(tensors[6], tensors[7], meta, ws, b, n, k)
            for _ in range(case['reps']):
                status = run(pointers,stream,b,n,k,cap,int(not cached))
                if status: raise RuntimeError((b,n,k,status))
                torch.npu.synchronize()
            selected,errors = check_rows(y,q,b,n,k,ids,ot,ct_,od,cd)
            rec = dict(b=b,n=n,k=k,phase=case['phase'],pairs=pairs,reps=case['reps'],device=opt.device,rows=selected,relative_l2=errors)
            print(json.dumps(rec),file=report,flush=True)
            if not all(np.isfinite(e) and e<0.025 for e in errors): print('accuracy:',rec,flush=True)

if __name__ == '__main__':
    main()
