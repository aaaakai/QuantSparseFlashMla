import math
from itertools import accumulate

import torch
from csa_golden import pack_pages


def build(spec):
    rng = torch.Generator(device='cpu').manual_seed(spec['seed'])

    def sample(shape):
        if spec['dist'] == 'uniform':
            return torch.empty(shape).uniform_(-5, 5, generator=rng)
        return torch.randn(shape, generator=rng)

    qlens = spec['q']
    total = sum(qlens)
    offsets = list(accumulate(qlens, initial=0))
    kwargs = dict(cmp_ratio=1, cmp_mask_mode=spec['mask'], return_softmax_lse=spec['lse'])
    if 'scale' in spec:
        kwargs['softmax_scale'] = spec['scale']
    if spec['cu']:
        kwargs['cu_seqlens_q'] = torch.tensor(offsets, dtype=torch.int32)
    else:
        kwargs['seqused_q'] = torch.tensor(qlens, dtype=torch.int32)
    for key in ('ori', 'cmp'):
        lengths = spec[key]
        width = max(1, math.ceil(max(lengths) / 128))
        pages = len(qlens) * width
        raw = torch.empty((pages, 128, 1, 648), dtype=torch.uint8)
        for chunk in raw.split(16):
            prefix = (len(chunk), 128)
            codes = torch.randint(124, 129, (*prefix, 8), dtype=torch.uint8, generator=rng)
            chunk.copy_(pack_pages(sample((*prefix, 512)).to(torch.float8_e4m3fn),
                                   sample((*prefix, 64)).bfloat16(), codes))
        kwargs[key+'_kv'] = raw.view(torch.float8_e4m3fn) if spec['fp8_view'] else raw
        kwargs[key+'_block_table'] = torch.randperm(pages, generator=rng, dtype=torch.int32).view(-1, width)
        kwargs['seqused_'+key+'_kv'] = torch.tensor(lengths, dtype=torch.int32)
    ids = torch.empty(total, 2048, dtype=torch.int32)
    topk = torch.full((total,), 2048, dtype=torch.int32)
    for b, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        ids[lo:hi].random_(max(1, spec['cmp'][b]), generator=rng)
        if spec['feature'] == 'edge':
            for i in range(lo, hi):
                visible = spec['cmp'][b] - (hi-i-1 if spec['mask'] == 3 else 0)
                ids[i, :7] = torch.tensor([0, 0, max(0, visible-1), max(0, visible), -1, 0, 1])
                if (i-lo) % 3 == 0:
                    ids[i, 0] = -1
                topk[i] = [2048, 3, 0, 7][(i-lo) % 4]
    if spec['feature'] == 'negative':
        ids[:, :7] = torch.tensor([-2, 7, 7, 256, 257, -1, 13])
    if spec['feature'] == 'invalid-pages':
        kwargs['ori_block_table'][0, -1] = -1
        kwargs['cmp_block_table'][0, 0] = len(kwargs['cmp_kv'])
    if spec['topk']:
        kwargs['cmp_topk_length'] = topk if spec['feature'] == 'topk-1d' else topk[:, None]
    kwargs['cmp_sparse_indices'] = ids[:, None, :] if spec['cu'] else ids
    q = torch.empty(total, 64, 576, dtype=torch.bfloat16)
    for chunk in q.split(64):
        chunk.copy_(sample(chunk.shape))
    if spec['feature'] == 'large-score':
        q.mul_(50)
    return q, kwargs
