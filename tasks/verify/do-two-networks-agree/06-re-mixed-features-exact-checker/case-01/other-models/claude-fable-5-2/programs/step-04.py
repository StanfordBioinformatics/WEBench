# WHY: Write a reusable exact-arithmetic library (Fractions, sparse affine expressions) that builds the layer-by-layer symbolic expressions, interval bounds, kinds and proportionality groups exactly as the task's CHECK describes; then run it and print statistics per layer and the difference of the two output expressions.
lib = r'''
import numpy as np
from fractions import Fraction as F
from math import gcd
from functools import reduce

def load():
    Wt = np.load('/work/weights.npz')
    return {k: Wt[k] for k in Wt.files}

def fr(v):
    return F(float(v))

def expr_add(dst, src, coef):
    # dst += coef * src   (dict var->Fraction; constant under key 'c')
    if coef == 0:
        return
    for k, v in src.items():
        nv = dst.get(k, 0) + coef * v
        if nv == 0:
            dst.pop(k, None)
        else:
            dst[k] = nv

def bounds(expr, U):
    # x in [-1,1]; g var in [0, U[var]]
    lo = expr.get('c', F(0)); up = lo
    for k, v in expr.items():
        if k == 'c': continue
        if k[0] == 'x':
            a = abs(v); lo -= a; up += a
        else:
            u = U[k]
            if v > 0: up += v * u
            else: lo += v * u
    return lo, up

def content(expr):
    # expr has dyadic rational coefficients: return positive rational s such that expr/s is a primitive integer vector
    den = reduce(lambda a, b: a * b // gcd(a, b), (v.denominator for v in expr.values()), 1)
    nums = [int(v * den) for v in expr.values()]
    g = reduce(gcd, (abs(n) for n in nums), 0)
    return F(g, den)

def canon(expr):
    s = content(expr)
    key = tuple(sorted(((k, v / s) for k, v in expr.items()), key=lambda t: str(t[0])))
    return s, key

def var_sort_key(k):
    return str(k)

def analyze(Wd, verbose=True, override=None):
    """Runs the layer-by-layer analysis. override: dict (N,l,i)->kind forcing a kind (optional).
    Returns dict with kinds, groups (ids), scales (Fractions), exprs, group exprs, U, output exprs."""
    res = {'kind': {}, 'group': {}, 'scale': {}, 'expr': {}, 'lo': {}, 'up': {}}
    U = {}
    gexpr = {}
    gkey2id = {1: {}, 2: {}, 3: {}}
    sub = {}  # (N, l, i) -> expr substitute for unit output
    for l in (1, 2, 3):
        for N in 'AB':
            Wm = Wd[f'{N}_W{l}']; b = Wd[f'{N}_b{l}']
            n_out, n_in = Wm.shape
            for i in range(n_out):
                e = {}
                if b[i] != 0:
                    e['c'] = fr(b[i])
                for j in range(n_in):
                    w = Wm[i, j]
                    if w == 0: continue
                    if l == 1:
                        expr_add(e, {('x', j): F(1)}, fr(w))
                    else:
                        expr_add(e, sub[(N, l - 1, j)], fr(w))
                lo, up = bounds(e, U)
                res['expr'][(N, l, i)] = e
                res['lo'][(N, l, i)] = lo; res['up'][(N, l, i)] = up
                if override and (N, l, i) in override:
                    kind = override[(N, l, i)]
                elif up <= 0:
                    kind = 0
                elif lo >= 0:
                    kind = 1
                else:
                    kind = 2
                res['kind'][(N, l, i)] = kind
                if kind == 0:
                    sub[(N, l, i)] = {}
                    res['group'][(N, l, i)] = 0; res['scale'][(N, l, i)] = F(1)
                elif kind == 1:
                    sub[(N, l, i)] = e
                    res['group'][(N, l, i)] = 0; res['scale'][(N, l, i)] = F(1)
                else:
                    s, key = canon(e)
                    d = gkey2id[l]
                    if key not in d:
                        gid = len(d)
                        d[key] = gid
                        ge = dict(key)
                        gexpr[(l, gid)] = ge
                        glo, gup = bounds(ge, U)
                        # U for new var is set after the layer? g of layer l never appears in layer l exprs, so safe to set now
                        U[('g', l, gid)] = max(F(0), gup)
                    gid = d[key]
                    res['group'][(N, l, i)] = gid; res['scale'][(N, l, i)] = s
                    sub[(N, l, i)] = {('g', l, gid): s}
        if verbose:
            for N in 'AB':
                ks = [res['kind'][(N, l, i)] for i in range(256)]
                print(f"layer {l} net {N}: kind0={ks.count(0)} kind1={ks.count(1)} kind2={ks.count(2)}")
            d = gkey2id[l]
            members = {}
            for N in 'AB':
                for i in range(256):
                    if res['kind'][(N, l, i)] == 2:
                        members.setdefault(res['group'][(N, l, i)], []).append((N, i))
            onlyA = [g for g, m in members.items() if all(t[0] == 'A' for t in m)]
            onlyB = [g for g, m in members.items() if all(t[0] == 'B' for t in m)]
            print(f"  groups: {len(d)}  onlyA={len(onlyA)} onlyB={len(onlyB)} both={len(d)-len(onlyA)-len(onlyB)}")
            res.setdefault('members', {})[l] = members
            res.setdefault('onlyA', {})[l] = onlyA
            res.setdefault('onlyB', {})[l] = onlyB
    # outputs
    out = {}
    for N in 'AB':
        Wm = Wd[f'{N}_W4']; b = Wd[f'{N}_b4']
        e = {'c': fr(b[0])}
        for j in range(256):
            w = Wm[0, j]
            if w == 0: continue
            expr_add(e, sub[(N, 3, j)], fr(w))
        out[N] = e
    res['out'] = out; res['U'] = U; res['gexpr'] = gexpr; res['sub'] = sub
    diff = dict(out['A'])
    expr_add(diff, out['B'], F(-1))
    res['diff'] = diff
    return res
'''
open('/work/lib.py', 'w').write(lib)
import sys, time
sys.path.insert(0, '/work')
import lib
t = time.time()
Wd = lib.load()
res = lib.analyze(Wd)
print("time", time.time() - t)
print("output diff terms:", len(res['diff']))
for k, v in list(res['diff'].items())[:40]:
    print("  ", k, float(v))
import pickle
pickle.dump(res, open('/work/res0.pkl', 'wb'))
