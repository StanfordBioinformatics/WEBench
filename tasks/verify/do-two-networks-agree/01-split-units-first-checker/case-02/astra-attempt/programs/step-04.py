# WHY: Independently verify the proposed certificate with exact rational weight algebra.
import numpy as np
from fractions import Fraction as F
from collections import defaultdict

W = np.load('/work/weights.npz')
C = dict(np.load('/work/candidate.npz'))
assert set(C) == {'verdict','x','a_kind','a_group','a_scale','b_kind','b_group','b_scale'}
for n in ['a','b']:
    assert np.all(C[n+'_kind'] == 2)
    assert np.all(C[n+'_group'] == np.floor(C[n+'_group']))
    assert np.all((C[n+'_group'] >= 0) & (C[n+'_group'] <= 511))
    assert np.all((C[n+'_scale'] >= 1e-12) & (C[n+'_scale'] <= 1e12))

def rational(v):
    return F(float(v))

def expression(n, layer, i):
    e = defaultdict(F)
    e[-1] = rational(W[f'{n}_b{layer}'][i])
    if layer == 1:
        for j,w in enumerate(W[f'{n}_W1'][i]):
            if w != 0:
                e[j] += rational(w)
    else:
        groups = C[n.lower()+'_group'][layer-2].astype(int)
        scales = C[n.lower()+'_scale'][layer-2]
        for j,w in enumerate(W[f'{n}_W{layer}'][i]):
            if w != 0:
                e[int(groups[j])] += rational(w)*rational(scales[j])
    return {k:v for k,v in e.items() if v}

previous_upper = None
total_identities = 0
for layer in range(1,4):
    reps, upper = {}, {}
    identities = 0
    for n in ['A','B']:
        for i in range(256):
            g = int(C[n.lower()+'_group'][layer-1,i])
            s = rational(C[n.lower()+'_scale'][layer-1,i])
            e = {k:v/s for k,v in expression(n,layer,i).items()}
            if g in reps:
                assert e == reps[g], (n,layer,i,g)
                identities += 1
            else:
                reps[g] = e
                u = e.get(-1,F(0))
                for k,v in e.items():
                    if k == -1:
                        continue
                    if layer == 1:
                        u += abs(v)
                    elif v > 0:
                        u += v*previous_upper[k]
                upper[g] = max(F(0),u)
    previous_upper = upper
    total_identities += identities
    print("Layer",layer,":",len(reps),"groups;",identities,
          "exact shared-group identities; largest upper bound",float(max(upper.values())))

a = expression('A',4,0)
b = expression('B',4,0)
assert a == b
print("Exact output identity verified; nonzero coefficients:",len(a))
print("Total exact group comparisons:",total_identities)
assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in C.values())
np.savez('/work/answer.npz', **C)
print("Saved /work/answer.npz")
