"""Correctness only: real capture and replay; independent uniform-attention oracle."""
import argparse
import gc
import itertools
import json
import math
import pathlib
import traceback

import torch
import torch_npu
from csa_golden import pack_pages
from qsmla_model_graph import attention


def manifest():
    return list(itertools.product(range(1, 21), (6, 1024, 4096, 8192), (1024,10240,102400,1048576)))


def make_pool(b, k, device, offset):
    w = k//128
    n = b*w
    m = min(11,n)
    physical = torch.linspace(0,n-1,m,dtype=torch.float64).round().long()
    pool = torch.empty((n,128,1,648), device=device, dtype=torch.uint8)
    rope = torch.zeros((1,128,64), dtype=torch.bfloat16)
    codes = torch.full((1,128,8), 127, dtype=torch.uint8)
    values = torch.arange(1,m+1).float() + offset
    for addr,val in zip(physical.tolist(),values):
        nope = val.expand(1,128,512).to(torch.float8_e4m3fn)
        pool[addr].copy_(pack_pages(nope, rope, codes)[0])
    slot = (torch.arange(w)[None,:] + 3*torch.arange(b)[:,None]+offset) % m
    return pool, physical[slot].int().to(device), values[slot]


def check(outputs, s, k, ids, o, c, b, ol, cl, lse):
    rows, expected, logs = [], [], []
    for seq in range(b):
        picks = {0, s//2, s-1, max(0,min(s-1,s-ol[seq])), max(0,min(s-1,s-cl[seq]-1))}
        for t in sorted(picks):
            oe = max(0, ol[seq]+t-s+1)
            ce = max(0, cl[seq]+t-s+1)
            ot = torch.arange(max(0,oe-128),oe,dtype=torch.long)
            ct = ids[:min(2039,ce)]
            ct = ct[(ct>=0)&(ct<ce)]
            vals = torch.cat((o[seq,ot//128],c[seq,ct//128]))
            expected.append(float(vals.mean()) if len(vals) else 0.)
            logs.append(math.log(len(vals)) if len(vals) else 0.)
            rows.append(seq*s+t)
    ix = torch.tensor(rows, device=outputs[0].device)
    y = outputs[0].index_select(0,ix).cpu().float()
    target = torch.tensor(expected).view(-1,1,1)
    err = ((y-target).abs()/target.abs().clamp_min(1)).max().item()
    assert math.isfinite(err) and err < .006, (s,k,b,err, list(zip(rows,y[:,0,0].tolist(),expected))[:20])
    ld = 0.
    if lse:
        logs = torch.tensor(logs).view(-1,1)
        ld = (outputs[1][0].index_select(0,ix).cpu()-logs).abs().max().item()
        assert ld < 1.e-4, ld
    else:
        assert outputs[1].numel()==0
    return len(rows), err, ld


def one(b,s,k,device,backend):
    rows = b*s
    free, _ = torch.npu.mem_get_info(device)
    need = 2*b*k*648 + rows*(64*(576+512)*2 + 2048*4 + 256) + (2<<30)
    if free < need:
        raise RuntimeError(f'Not enough free HBM: {free} < {need}')
    q = torch.zeros((rows,64,576),dtype=torch.bfloat16,device=device)
    ori, ot, o = make_pool(b,k,device,0)
    cmp, ct, c = make_pool(b,k,device,4)
    ids = (torch.arange(2048)*509+41)%k
    ids[2039] = -1
    idx = torch.empty((rows,1,2048),device=device,dtype=torch.int32)
    idx.copy_(ids.to(device,dtype=torch.int32))
    ol = torch.full((b,),k,dtype=torch.int32,device=device)
    cl = ol.clone()
    lse = ((b + (k==1024))%2)==0
    args = (q,ori,cmp,ot,ct,idx,ol,cl,lse)
    # Compile the specialization selected by this exact model shape before capture.
    attention(*args)
    torch.npu.synchronize()
    if backend=='native':
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            outputs = attention(*args)
        g.replay()
    else:
        torch._dynamo.reset()
        f = torch.compile(attention,backend='npugraph_ex',fullgraph=True,dynamic=False,
                          options={'clone_input': False})
        outputs = f(*args)
    initial = check(outputs,s,k,ids,o,c,b,[k]*b,[k]*b,lse)
    ol2 = [max(0,k-1-(i*31)%257) for i in range(b)]
    cl2 = [max(0,k-127-(i*19)%257) for i in range(b)]
    if b>1:
        ol2[0],cl2[0] = 0,0
    ol.copy_(torch.tensor(ol2,dtype=torch.int32))
    cl.copy_(torch.tensor(cl2,dtype=torch.int32))
    if backend=='native':
        g.replay()
    else:
        outputs = f(*args)
    changed = check(outputs,s,k,ids,o,c,b,ol2,cl2,lse)
    torch.npu.synchronize()
    return dict(lse=lse,initial=initial,changed=changed,physical_pages=b*k//128,backend=backend)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('card',type=int)
    p.add_argument('out',type=pathlib.Path)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--case',nargs=3,type=int)
    p.add_argument('--backend',choices=('native','npugraph_ex'),default='native')
    a = p.parse_args()
    torch.npu.set_device(a.card)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    cases = [tuple(a.case)] if a.case else [x for i,x in enumerate(manifest()) if (i//16 + i%16)%a.shards==a.shard]
    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            if r['status']=='PASS' and r['backend']==a.backend:
                done.add(tuple(r['case']))
    for case in cases:
        if case in done:
            continue
        try:
            with torch.inference_mode():
                result = one(*case, f'npu:{a.card}',a.backend)
            rec = dict(status='PASS',case=case,card=a.card,**result)
        except Exception:
            rec = dict(status='FAIL',case=case,card=a.card,backend=a.backend,error=traceback.format_exc())
        print(json.dumps(rec),flush=True)
        with a.out.open('a') as f:
            f.write(json.dumps(rec)+'\n')
        if rec['status']!='PASS':
            raise SystemExit(1)
        if a.backend!='native':
            torch._dynamo.reset()
        gc.collect()
        torch.npu.empty_cache()


if __name__=='__main__':
    main()
