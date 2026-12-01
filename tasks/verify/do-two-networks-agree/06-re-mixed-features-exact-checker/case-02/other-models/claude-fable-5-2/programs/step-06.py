# WHY: Inspect the structure of the perturbed layer-2 units (sign pattern of g-coefficients, constants, interval bounds) and compare with the matched units; also look at raw W2 sparsity/sign patterns. Weight-only algebra + interval bounds.
import numpy as np, pickle
from fractions import Fraction as F
from collections import defaultdict, Counter
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
l = 2
mem = info[l]
gv = [('g', 1, k) for k in range(181)]
def describe(N, i):
    e = exprs[N][l-1][i]
    cs = [e.get(v, F(0)) for v in gv]
    pos = [(float(c), k) for k, c in enumerate(cs) if c > 0]
    neg = [(float(c), k) for k, c in enumerate(cs) if c < 0]
    nx = sum(1 for v in e if v != 'c' and v[0] == 'x')
    ubc = sum(float(c) * float(U[(1, k)]) for c, k in pos); lbc = sum(float(c) * float(U[(1, k)]) for c, k in neg)
    return dict(const=float(e.get('c', 0)), npos=len(pos), nneg=len(neg), nx=nx, pos_sum_u=ubc, neg_sum_u=lbc, toppos=sorted(pos, reverse=True)[:4])
print("== perturbed pairs (A unit, B unit) ==")
for (ia, ib, r, d, dc) in pairs[:12]:
    da = describe('A', ia)
    print("A", ia, "kind", cert['A']['kind'][1][ia], da)
    print("     perturbed ks:", {k: float(v) for k, v in d.items()}, "U of those:", [float(U[(1, k)]) for k in d])
print("== matched groups sample ==")
both = [g for g, m in mem.items() if any(t[0] == 'A' for t in m) and any(t[0] == 'B' for t in m)]
for g in both[:8]:
    N, i = mem[g][0][0], mem[g][0][1]
    print(N, i, describe(N, i))
# global stats
st = Counter()
for (ia, ib, r, d, dc) in pairs:
    da = describe('A', ia)
    st[("npos", da['npos'])] += 1
print(sorted(st.items()))
st2 = Counter()
for g in both:
    N, i = mem[g][0][0], mem[g][0][1]
    da = describe(N, i)
    st2[(da['npos'] > 0, da['nneg'] > 0, da['nx'] > 0)] += 1
print("matched: (haspos, hasneg, hasx) ->", dict(st2))
# U values of layer-1 groups
Us = np.array([float(U[(1, k)]) for k in range(181)])
print("layer-1 U: min %.4g max %.4g" % (Us.min(), Us.max()), np.round(np.sort(Us)[:20], 4))
# kinds of stable layer-2 units and their expression structure
for N in "AB":
    for i in range(256):
        if cert[N]['kind'][1][i] != 2:
            da = describe(N, i)
            print(N, i, "kind", cert[N]['kind'][1][i], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in da.items() if k != 'toppos'})
