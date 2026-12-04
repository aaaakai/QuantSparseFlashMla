import argparse
import ctypes as C
import gc
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
import torch_npu
from qsmla_model_graph import attention
from guard import wait_for_slot
from validate_csa import pool
from csa_golden import decode_records


def load_bridge(root, host_meta=False):
    spec = importlib.util.spec_from_file_location('cann_case',root/'bench.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run=C.CDLL(str(root/'bridge.so')).run_csa
    run.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_uint64,C.c_int]
    md=mod.metadata_builder(root, host_meta)
    return mod,run,md


def measure(fn,reps):
    samples=[]
    for i in range(reps+2):
        start=time.perf_counter_ns()
        out=fn()
        torch.npu.synchronize()
        dt=(time.perf_counter_ns()-start)/1000
        if i>=2:
            samples.append(dt)
        if i!=reps+1:
            del out
    return out,samples


def test(case,device,version,common):
    b,n,k=case
    mod,bridge,meta,qpat,oraw,craw,coraw,ccraw,od,cd,cod,ccd,ids,ot,ctab,idev,otdev,ctdev,cu,ol,cl,pairs,reps=common
    ac=version.startswith('cann')
    t=b*n
    pages = b * ot.shape[1]
    def tiled(cpu,count):
        return cpu.to(device).repeat(math.ceil(count/len(cpu)),1,1,1)[:count]
    wait_for_slot(device)
    free,_=torch.npu.mem_get_info(device)
    expected=2*pages*128*(584 if ac else 648)+t*64*2*((512 if ac else 576)+512)+(3<<30)
    if free<expected:
        raise RuntimeError(f'HBM free {free} < {expected}')
    ori,cmp=[tiled(x,pages) for x in ((coraw,ccraw) if ac else (oraw,craw))]
    qp=torch.cat([qpat[...,:448],qpat[...,512:]],-1) if ac else qpat
    q=qp.to(device).repeat(math.ceil(t/len(qp)),1,1)[:t]
    if ac:
        cap=512*1024**2
        sinks=torch.full((64,),-float('inf'),device=device)
        empty=torch.empty(1,device=device,dtype=torch.float32)
        def metadata(length):
            output = torch.empty(2048, dtype=torch.int32, device=device)
            workspace = torch.empty(cap, dtype=torch.uint8, device=device)
            meta(cu, ol, output, workspace, b, n, length)
            return output

        def invoke(md):
            y = torch.empty_like(q)
            ws = torch.empty(cap, dtype=torch.uint8, device=device)
            tensors = (q, ori, cmp, idev, otdev, ctdev, cu, ol, md, y, empty, ws, sinks)
            ptrs = (C.c_void_p * len(tensors))(*(x.data_ptr() for x in tensors))
            stream = torch.npu.current_stream(device).npu_stream
            rc = bridge(ptrs, stream, b, n, k, cap, 0)
            if rc:
                raise RuntimeError(('bridge', rc))
            return y

        if version == 'cann':
            # Historical caller validates device lengths and rebuilds CANN metadata every call.
            def fn():
                boundaries = cu.tolist()
                olen, clen = ol.tolist(), cl.tolist()
                assert olen == clen and boundaries[-1] == t
                return invoke(metadata(olen[0]))
        else:
            # This sweep holds lengths and shapes fixed, so CANN's metadata can be reused.
            md = metadata(k)
            def operator():
                return invoke(md)
            operator()
            torch.npu.synchronize()
            if version == 'cann_eager':
                fn = operator
            else:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    output = operator()
                def fn():
                    graph.replay()
                    return output
    else:
        args = (q, ori, cmp, otdev, ctdev, idev, ol, cl, False)
        def operator():
            return attention(*args)[0]
        operator()
        torch.npu.synchronize()
        if version == 'eager':
            fn = operator
        else:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = operator()
            def fn():
                graph.replay()
                return output
    torch.npu.synchronize()
    wait_for_slot(device)
    window_start_ns=time.time_ns()
    y,samples=measure(fn,reps)
    window_end_ns=time.time_ns()
    checks=[]
    for row in sorted({0,max(0,n-k),t//2,t-1}):
        j,r=divmod(row,n)
        end=max(0,k-n+r+1)
        oi=np.arange(max(0,end-128),end); ci=ids[j,r]; ci=ci[ci>=0]
        k1,k2=(cod,ccd) if ac else (od,cd)
        keys=torch.cat([k1[ot[j,oi//128]%16,oi%128],k2[ctab[j,ci//128]%16,ci%128]])
        actual=y[row].float().cpu()
        ref=((qp[row%len(qp)].float()@keys.T/24).softmax(-1)@keys[:,:512]) if len(keys) else torch.zeros_like(actual)
        checks.append(((actual-ref).norm()/ref.norm().clamp_min(1.e-8)).item())
    return dict(case=case,version=version,pairs=pairs,us=samples,median_us=median(samples),window_ns=[window_start_ns,window_end_ns],pid=os.getpid(),
                mfu=100*pairs*128*((512 if ac else 576)+512)/432e6/median(samples),
                relative_l2=checks,valid=all(math.isfinite(e) and e<.025 for e in checks))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('card',type=int);ap.add_argument('out',type=Path)
    ap.add_argument('--case',nargs=3,type=int);ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--batches',nargs='+',type=int);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--s2',type=int);ap.add_argument('--reps',type=int,default=7)
    ap.add_argument('--versions', nargs='+', choices=('eager','graph','cann','cann_eager','cann_graph'),
                    default=('eager','graph','cann_eager','cann_graph'))
    ap.add_argument('--grid',choices=('fine_prefill','decode'),required=True)
    ap.add_argument('--host-meta',action='store_true',help='use the matching source metadata producer for CANN')
    a=ap.parse_args()
    d=f'npu:{a.card}';torch.npu.set_device(d);torch.npu.set_compile_mode(jit_compile=False);torch.set_num_threads(2)
    mod,run,md=load_bridge(Path(os.environ.get('COMPARISON_DIR', Path(__file__).resolve().parent / 'cann_comparison')), a.host_meta)
    torch.manual_seed(817)
    qp=torch.randn(67,64,576,dtype=torch.bfloat16)
    o,c=pool(16),pool(16)
    co,cod=mod.adapt_cache(o);cc,ccd=mod.adapt_cache(c)
    od,cd=[decode_records(x).reshape(16,128,576) for x in (o,c)]
    if a.case:
        cases = [tuple(a.case)]
    elif a.grid == 'fine_prefill':
        cases = list(itertools.product((1,), (1024,4096,8192), range(1024,131073,1024)))
    else:
        widths = sorted({2**e for e in range(10,21)} | {10240,102400})
        cases = list(itertools.product(range(1,21), (6,), widths))
    if any(not (1 <= b <= 20 and 6 <= n <= 8192 and 0 < k <= 1048576) for b,n,k in cases):
        raise ValueError('Expected B=1..20, S1=6..8192, S2=1..1048576')
    done=set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r=json.loads(line)
            if r['valid']:done.add((tuple(r['case']),r['version']))
    for i,(b,n,k) in enumerate(cases):
        case=(b,n,k)
        if (a.batches and b not in a.batches) or (a.case and case!=tuple(a.case)) or (a.s2 is not None and k!=a.s2) or (not a.case and (i//12+i%12)%a.shards!=a.shard): continue
        order=tuple(a.versions);perm=i%len(order);order=order[perm:]+order[:perm]
        if all((case,v) in done for v in order):continue
        ids,ot,ctab,pairs=mod.case_indices(b,n,k)
        idev,otdev,ctdev=[torch.as_tensor(x,device=d) for x in (ids.reshape(b*n,2048),ot,ctab)]
        cu=torch.arange(b+1,dtype=torch.int32,device=d)*n
        ol=torch.full((b,),k,dtype=torch.int32,device=d);cl=ol.clone()
        common=(mod,run,md,qp,o,c,co,cc,od,cd,cod,ccd,ids,ot,ctab,idev,otdev,ctdev,cu,ol,cl,pairs,a.reps)
        for version in order:
            if (case,version) in done:continue
            r=test(case,d,version,common);r['card']=a.card
            with a.out.open('a') as f:f.write(json.dumps(r)+'\n')
            print(case,version,r['valid'],round(r['median_us']),max(r['relative_l2']),flush=True)
            if not r['valid']:
                raise RuntimeError(f'Precision check failed: {case}, {version}')
            gc.collect();torch.npu.empty_cache()
        del ids,ot,ctab,common,idev,otdev,ctdev


if __name__=='__main__':
    with torch.inference_mode():main()
