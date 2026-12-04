"""Compare windowed and original Decode page descriptors directly on device."""
import json
import sys
import torch
import torch_npu
import catlass.tla as tla
from csa_flat_binding import launch_args
from qsmla_csa_model import base, resolve_model


def check(card):
    dev=f'npu:{card}'
    torch.npu.set_device(dev)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(8174)
    torch.set_num_threads(2)
    cache={}
    unused_cmp = torch.empty(1, device=dev, dtype=torch.uint8)  # Both tested modes only resolve descriptors.
    batch,span,cw,slots=13,6,8192,2048
    rows=batch*span
    for test,(ow,cpages) in enumerate(((16,32768),(17,13*8192),(263,14*8192+3),
                                       (8191,32*8192),(8192,33*8192+91))):
        opages=25000
        ot=torch.randint(opages,(batch,ow),dtype=torch.int32)
        ct=torch.randint(cpages,(batch,cw),dtype=torch.int32)
        for t,cap in ((ot,opages),(ct,cpages)):
            t[::2,-1]=-1; t[1::2,-2]=cap; t[:,3]=t[:,2]
        # Rows at both sides of an 8-page boundary, small effective lengths,
        # table ends, and lengths outside capacity, all update on device.
        oends=[0,1,4,127,128,129,1023,1024,1025,ow*128-127,ow*128-1,ow*128,ow*128+9]
        cends=[0,1,4,127,128,129,1023,1024,1025,cw*128-127,cw*128-1,cw*128,cw*128+9]
        idx=torch.randint(-7,cw*128+17,(rows,slots),dtype=torch.int32)
        idx[::3,100] = -1; idx[1::3,0]=-1; idx[:,1:6]=torch.tensor([0,128,128,-7,255],dtype=torch.int32)
        args=[t.to(dev) for t in (ot,ct,idx,torch.tensor(oends,dtype=torch.int32),torch.tensor(cends,dtype=torch.int32))]
        reference=None
        for narrow in (False,True):
            out=torch.empty((rows,128+slots),dtype=torch.int32,device=dev)
            ts=(*args[:3],out,*args[3:],unused_cmp)
            scalars=tuple(tla.Int32(v) for v in (rows,batch,0,span,span,0,ow,cw,opages,cpages,slots))
            kernel,launch=launch_args(cache,narrow,resolve_model,ts,scalars,(False,True,narrow),base.NPU_ARCH)
            kernel(*launch,block_num=min(rows,2*base._cube_cores(out.device)))
            current=out.cpu()
            if narrow: assert torch.equal(reference,current),(ow,cpages,(current!=reference).sum().item())
            else: reference=current
        print(json.dumps(dict(status='PASS',ori_width=ow,cmp_physical_pages=cpages,descriptor_entries=current.numel(),bitwise=True)),flush=True)
if __name__=='__main__':
    with torch.inference_mode():check(int(sys.argv[1]))
