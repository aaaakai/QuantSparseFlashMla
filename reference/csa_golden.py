"""CPU reference for CSA ratio 1 on packed model KV. No NPU or DSL dependencies.

Implements the CSA row selection from GeneralizedSFAQuant.calculate_by_bnsd /
gather_cmp_kv. The upstream dense attention is adapted to QK=576, V=512.
"""
from bisect import bisect_right
from itertools import accumulate
import torch


def pack_pages(nope, rope, scale_codes):
    """Pack already-quantized [P,128,D] E4M3, BF16 and raw E8M0 bytes."""
    pages = nope.size(0)
    if (nope.shape != (pages, 128, 512) or nope.dtype != torch.float8_e4m3fn
            or rope.shape != (pages, 128, 64) or rope.dtype != torch.bfloat16
            or scale_codes.shape != (pages, 128, 8) or scale_codes.dtype != torch.uint8):
        raise ValueError('Expected E4M3 [P,128,512], BF16 [P,128,64], E8M0 bytes [P,128,8]')
    payload = torch.cat((nope.contiguous().view(torch.uint8), rope.contiguous().view(torch.uint8)), dim=-1)
    return torch.cat((payload.flatten(1), scale_codes.flatten(1)), dim=-1).view(pages, 128, 1, 648)


def page_planes(pool):
    if (pool.ndim != 4 or pool.shape[1:] != (128, 1, 648) or not pool.is_contiguous()
            or pool.dtype not in (torch.uint8, torch.float8_e4m3fn)):
        raise ValueError('Expected contiguous packed KV pages [P,128,1,648]')
    pages = pool.size(0)
    flat = pool.view(torch.uint8).view(pages, 128 * 648)
    return flat[:, :128 * 640].view(pages, 128, 640), flat[:, 128 * 640:].view(pages, 128, 8)


def _decode(payload, codes, fp64):
    dtype = torch.float64 if fp64 else torch.float32
    fp8 = payload[..., :512].contiguous().view(torch.float8_e4m3fn).to(dtype).reshape(-1, 8, 64)
    scales = codes.contiguous().view(torch.float8_e8m0fnu).to(dtype).reshape(-1, 8, 1)
    nope = (fp8 * scales).reshape(-1, 512)
    if not fp64:
        nope = nope.bfloat16().float()
    rope = payload[..., 512:].contiguous().view(torch.bfloat16).to(dtype).reshape(-1, 64)
    return torch.cat((nope, rope), dim=1)


def decode_records(pool, fp64=False):
    """Decode complete physical pages. A nominal token slice is not a packed record."""
    return _decode(*page_planes(pool), fp64)


def _read(pool, table, tokens, fp64):
    tokens = torch.tensor(tokens, dtype=torch.int64)
    page = table[tokens // 128].long()
    ok = (page >= 0) & (page < len(pool))
    page, lane = page[ok], tokens[ok] % 128
    payload, codes = page_planes(pool)
    return _decode(payload[page, lane], codes[page, lane], fp64)


@torch.no_grad()
def run(q, quant_mode=2, *, ori_kv, ori_block_table, seqused_ori_kv, cmp_kv, cmp_block_table,
        seqused_cmp_kv, cmp_sparse_indices, cu_seqlens_q=None, seqused_q=None, cmp_topk_length=None,
        cmp_ratio=1, cmp_mask_mode=3, softmax_scale=None, return_softmax_lse=False,
        rows=None, fp64=False):
    if quant_mode != 2 or cmp_ratio != 1 or cmp_mask_mode not in (0, 3):
        raise ValueError('Expected model CSA (quant_mode=2, cmp_ratio=1)')
    if (cu_seqlens_q is None) == (seqused_q is None):
        raise ValueError('Specify one query length representation')
    offsets = cu_seqlens_q.tolist() if cu_seqlens_q is not None else list(accumulate(seqused_q.tolist(), initial=0))
    picks = list(range(len(q))) if rows is None else list(rows)
    dtype = torch.float64 if fp64 else torch.float32
    y = torch.zeros((len(picks), 64, 512), dtype=dtype if fp64 else q.dtype)
    lse = torch.zeros((1, len(picks), 64) if return_softmax_lse else (0,), dtype=dtype)
    ids = cmp_sparse_indices.reshape(len(q), 2048)
    scale = 576**-0.5 if softmax_scale is None else float(softmax_scale)
    for dst, t in enumerate(picks):
        b = bisect_right(offsets, t) - 1
        ori_len, cmp_len = int(seqused_ori_kv[b]), int(seqused_cmp_kv[b])
        end = ori_len - (offsets[b+1] - t) + 1
        ori = _read(ori_kv, ori_block_table[b], range(max(0, end-128), min(ori_len, end)), fp64)
        limit = cmp_len if cmp_mask_mode == 0 else cmp_len - (offsets[b+1] - t) + 1
        scan = min(2048, limit, int(cmp_topk_length.reshape(-1)[t]) if cmp_topk_length is not None else 2048)
        tokens = []
        for idx in ids[t, :max(0, scan)].tolist():
            if idx == -1:
                break
            if 0 <= idx < limit:
                tokens.append(idx)
        cmp = _read(cmp_kv, cmp_block_table[b], tokens, fp64)
        keys = torch.cat((ori, cmp))
        if len(keys):
            logits = (q[t].to(dtype) @ keys.T) * scale
            maxima = logits.amax(1, keepdim=True)
            p = (logits - maxima).exp()
            denom = p.sum(1, keepdim=True)
            weights = p if fp64 else p.bfloat16().float()
            y[dst] = (weights @ keys[:, :512]) / denom
            if return_softmax_lse:
                lse[0, dst] = (maxima + denom.log()).flatten()
    return y, lse
