import argparse, gc, json, os, sys
from pathlib import Path

root = Path(os.environ['QSMLA_ROOT'])
sys.path.insert(0, str(root/'benchmarks'))
import bench_batch as bb
import torch
from csa_golden import decode_records

p=argparse.ArgumentParser();p.add_argument('cases');p.add_argument('card',type=int);p.add_argument('out');p.add_argument('--reps',type=int,default=7);args=p.parse_args()
with torch.inference_mode():
 d=f'npu:{args.card}'; torch.npu.set_device(d);torch.npu.set_compile_mode(jit_compile=False);torch.set_num_threads(2)
 mod,run,md=bb.load_bridge(root/'benchmarks/cann_comparison');torch.manual_seed(817)
 qp=torch.randn(67,64,576,dtype=torch.bfloat16);state=torch.random.get_rng_state();o,c=bb.pool(16),bb.pool(16);torch.random.set_rng_state(state);co,cod=mod.adapt_cache();cc,ccd=mod.adapt_cache()
 od,cd=[decode_records(x).reshape(16,128,576) for x in (o,c)]
 out=Path(args.out);done={(tuple(r['case']),r['version']) for r in (map(json.loads,out.read_text().splitlines()) if out.exists() else ()) if r['valid']}
 for ix,line in enumerate(Path(args.cases).read_text().splitlines()):
  b,n,k=case=tuple(map(int,line.split())); versions=('eager','graph') if ix%2==0 else ('graph','eager');todo=[v for v in versions if (case,v) not in done]
  if not todo:continue
  ids,ot,ct,pairs=mod.case_indices(b,n,k);idev,otdev,ctdev=[torch.as_tensor(x,device=d) for x in (ids.reshape(b*n,2048),ot,ct)]
  cu=torch.arange(b+1,dtype=torch.int32,device=d)*n;ol=torch.full((b,),k,dtype=torch.int32,device=d);cl=ol.clone()
  common=(mod,run,md,qp,o,c,co,cc,od,cd,cod,ccd,ids,ot,ct,idev,otdev,ctdev,cu,ol,cl,pairs,args.reps)
  for v in todo:
   r=bb.test(case,d,v,common);r['card']=args.card
   with out.open('a') as f:print(json.dumps(r),file=f,flush=True)
   print(case,v,round(r['median_us'],2),round(r['mfu'],2),r['valid'],flush=True)
   if not r['valid']:raise RuntimeError(r)
   gc.collect();torch.npu.empty_cache()
  del ids,ot,ct,common,idev,otdev,ctdev
