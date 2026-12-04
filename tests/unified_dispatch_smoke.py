import torch, torch_npu, qsmla
from qsmla_model_graph import attention
from validate_csa import pool

def main():
    device='npu:0'; torch.npu.set_device(device); torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(127); b,s,k=2,6,1024; total=b*s; pages=k//128
    q=torch.randn((total,64,576),device=device,dtype=torch.bfloat16)
    ori,cmp=pool(b*pages),pool(b*pages)
    ot=torch.arange(b*pages,dtype=torch.int32,device=device).view(b,pages)
    ct=ot.clone()
    idx=torch.randint(0,k,(total,1,2048),dtype=torch.int32,device=device)
    idx[:,:,1024:]=-1
    ol=torch.full((b,),k,dtype=torch.int32,device=device); cl=ol.clone()
    cu=torch.arange(b+1,dtype=torch.int32,device=device)*s
    args=(q,ori.to(device),cmp.to(device),ot,ct,idx,ol,cl,True)
    gy,gl=attention(*args)
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        gy,gl=attention(*args)
    graph.replay()
    ey,el=qsmla.run(q,ori_kv=args[1],ori_block_table=ot,seqused_ori_kv=ol,
        cmp_kv=args[2],cmp_sparse_indices=idx,cmp_block_table=ct,seqused_cmp_kv=cl,
        cu_seqlens_q=cu,return_softmax_lse=True)
    torch.npu.synchronize()
    yd=(ey.float()-gy.float()).abs().max().item(); ld=(el-gl).abs().max().item()
    assert yd==0.0 and ld==0.0,(yd,ld)
    print({'status':'PASS','case':[b,s,k],'eager_graph_max_abs':yd,'lse_max_abs':ld})

if __name__=='__main__':
    with torch.inference_mode(): main()
