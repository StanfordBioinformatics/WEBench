# WHY: build two variant candidates (counter-1 modulus 5 and 3) whose counter-2 / P2 / R2 rows are weight-identical to the main candidate, so that block's wrap behaviour can be exercised within 4096 steps via EXECUTE
import numpy as np, json, sys
sys.path.insert(0,'/work')
import gru_build
main, idx, D = gru_build.build(W)
ans = np.load('/work/answer.npz')
for k in main: assert np.array_equal(main[k], ans[k])
H = 48
blk = [idx['c2_%d'%k] for k in range(8)] + [idx['P2'], idx['R2']]
for name, preset in (('varA', 59), ('varB', 61)):
    v, idx_v, _ = gru_build.build(W, preset1=preset)
    assert idx_v == idx
    for u in blk:
        for g in range(3):
            assert np.array_equal(v['W_hh'][g*H+u], main['W_hh'][g*H+u])
            assert np.array_equal(v['W_ih'][g*H+u], main['W_ih'][g*H+u])
            assert v['b_hh'][g*H+u]==main['b_hh'][g*H+u] and v['b_ih'][g*H+u]==main['b_ih'][g*H+u]
    assert np.array_equal(v['V'], main['V']) and np.array_equal(v['c'], main['c'])
    # rows that differ between variant and main: only counter-1 bits and P1
    diff_units = sorted(set(np.nonzero(np.any(v['W_hh']!=main['W_hh'],axis=1) | (v['b_hh']!=main['b_hh']))[0] % H))
    inv = {vv:kk for kk,vv in idx.items()}
    print(name, 'preset1', preset, 'units whose rows differ from main:', [inv[u] for u in diff_units])
    np.savez('/work/%s.npz'%name, **v)
# which hidden units feed the counter-2 block gates (nonzero columns), by name
inv = {vv:kk for kk,vv in idx.items()}
for u in blk:
    cols = sorted(set(np.nonzero(main['W_hh'][[u, H+u, 2*H+u]])[1]))
    print(inv[u], 'reads', [inv[c] for c in cols], ' W_ih rows zero:', not np.any(main['W_ih'][[u,H+u,2*H+u]]))
