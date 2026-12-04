"""Deterministic CSA regression matrix. Each generated ATK case embeds its recipe."""
from itertools import product


def recipes():
    result = []

    def add(name, q, ori, cmp, **updates):
        spec = dict(name=name, q=q, ori=ori, cmp=cmp, mask=3, topk=False, cu=True,
                    lse=True, feature='random', fp8_view=False, dist='normal', rows=None,
                    seed=880100 + len(result))
        spec.update(updates)
        result.append(spec)

    for n in (129, 1, 127, 128, 130, 2047, 2048, 2049):
        add(f'decode-kv{n}', [6], [n], [n])
    for mask, lse, cu, topk in product((0, 3), (False, True), (False, True), (False, True)):
        add(f'ragged-m{mask}-lse{int(lse)}-cu{int(cu)}-top{int(topk)}',
            [0, 4, 5, 2], [0, 0, 130, 12], [0, 12, 258, 0], mask=mask, topk=topk,
            cu=cu, lse=lse, fp8_view=(cu != lse), dist='uniform' if cu else 'normal', feature='edge')
    add('empty-visible', [4], [0], [0])
    add('invalid-physical-pages', [6], [256], [257], feature='invalid-pages')
    add('large-score', [6], [1024], [4096], feature='large-score')
    add('negative-nonterminator', [5], [128], [257], mask=0, feature='negative')
    add('topk1d-scale', [6], [129], [2304], topk=True, feature='topk-1d', scale=0.02)
    add('decode-b20', [6]*20, [10240]*20, [10240]*20)
    add('prefill-129', [129], [512], [2304])
    add('prefill-b2', [128, 128], [2304]*2, [2304]*2)
    add('prefill-8k-16k', [8192], [16384], [16384], rows=[0, 1, 127, 128, 2047, 2048, 4095, 4096, 8190, 8191])
    for t, kv in product((1, 2, 7, 8, 15, 16, 17, 32, 63), (31, 64, 126, 256, 511, 1025, 2051, 3072)):
        j = len(result) - 33
        add(f'grid-q{t}-k{kv}', [t], [kv], [kv + (j % 3)], mask=3 if (j // 2) % 2 else 0,
            topk=bool((j // 4) % 2), cu=bool((j // 8) % 2), lse=bool((j // 3) % 2),
            dist='uniform' if j % 2 == 0 else 'normal', fp8_view=bool((j // 5) % 2))
    add('decode-kv1M', [6], [1048576], [1048576], feature='upper_border')
    # Append new cases to keep the published IDs and seeds reproducible.
    add('variable-decode', [6]*5, [2047,2049,1921,2046,1933], [2049,2047,1923,2045,1931])
    add('variable-early-rows', [2051]*2, [1025,1151], [1153,1027],
        rows=[0,896,897,898,1025,1026,2050,2051,2950,2951,3074,3075,4101])
    add('variable-page-tail', [1025]*2, [10239,10241], [10241,10237],
        rows=[0,1,127,128,512,1023,1024,1025,1026,1537,2048,2049])
    add('variable-long-prefill', [4093], [100003], [99991], rows=[0,1,127,128,2047,2048,4091,4092])
    # Half of the finite-input recipes exercise the uniform distribution.
    for spec in [s for s in result[:33] if s['dist'] == 'normal' and s['feature'] == 'random'][:9]:
        spec['dist'] = 'uniform'
    return result
