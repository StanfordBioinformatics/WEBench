# WHY: exact symbolic (affine-expression + interval-bound) analysis of both networks over the box, following the grader's CHECK; builds the canonical certificate candidate and compares the two output expressions exactly. No network is evaluated at any point.
import numpy as np, time, pickle
from math import gcd
from fractions import Fraction
from functools import reduce

t0 = time.time()

def to_int_common(arrs):
    e = 0
    while True:
        ok = True
        for a in arrs:
            s = a * (2.0**e)
            if not np.all(s == np.round(s)):
                ok = False; break
        if ok: break
        e += 1
        if e > 300: raise RuntimeError("not dyadic?")
    outs = []
    for a in arrs:
        s = a * (2.0**e)
        o = np.empty(a.shape, dtype=object)
        for idx, v in np.ndenumerate(s):
            o[idx] = int(v)
        outs.append(o)
    return outs, e

NX = 17  # const + 16 inputs

def compute_bounds(M, U):
    # M: int object array rows [const, x(16), g...]; U: list of Fractions (upper bounds of g vars, in column order)
    n, nc = M.shape
    ub = []; lb = []
    for i in range(n):
        row = M[i]
        c = row[0]
        sx = sum(abs(v) for v in row[1:NX])
        up = Fraction(c + sx); lo = Fraction(c - sx)
        for j in range(NX, nc):
            v = row[j]
            if v > 0:
                up += v * U[j - NX]
            elif v < 0:
                lo += v * U[j - NX]
        ub.append(up); lb.append(lo)
    return ub, lb

nets = {}
for N in "AB":
    d = {}
    for l in (1, 2, 3, 4):
        (Wi, bi), e = to_int_common([np.asarray(W[f"{N}_W{l}"]), np.asarray(W[f"{N}_b{l}"])])
        d[l] = (Wi, bi, e)
    nets[N] = d

# state per net: S (substituted expressions of previous layer), exponent
state = {}
for N in "AB":
    S0 = np.zeros((16, NX), dtype=object)
    for i in range(16):
        S0[i, 1 + i] = 1
    state[N] = (S0, 0)

U = []          # upper bounds for all g vars so far (column order)
cert = {N: {"kind": np.zeros((3, 256)), "group": np.zeros((3, 256)), "scale": np.ones((3, 256))} for N in "AB"}
info = {}
for l in (1, 2, 3):
    Ms = {}
    for N in "AB":
        S, eS = state[N]
        Wi, bi, e = nets[N][l]
        M = Wi.dot(S)
        M[:, 0] = M[:, 0] + bi * (2 ** eS)
        Ms[N] = (M, e + eS)
    groups = {}   # primitive vector -> group id
    newU = []
    kinds = {}
    for N in "AB":
        M, eM = Ms[N]
        ub, lb = compute_bounds(M, U)
        kind = np.zeros(256, dtype=int); grp = np.zeros(256, dtype=int); scl = [Fraction(1)] * 256
        gnum = [0] * 256
        for i in range(256):
            if ub[i] <= 0:
                kind[i] = 0
            elif lb[i] >= 0:
                kind[i] = 1
            else:
                kind[i] = 2
                row = M[i]
                g = reduce(gcd, [abs(int(v)) for v in row])
                p = tuple(int(v) // g for v in row)
                if p not in groups:
                    groups[p] = len(groups)
                    # upper bound of e = p (as expression) : ub[i] / g  (numerators share exponent)
                    newU.append(max(Fraction(0), ub[i] / g))
                grp[i] = groups[p]
                scl[i] = Fraction(g, 2 ** eM)
                gnum[i] = g
        kinds[N] = (kind, grp, scl, gnum, ub, lb)
        cert[N]["kind"][l - 1] = kind
        cert[N]["group"][l - 1] = grp
        for i in range(256):
            f = float(scl[i])
            assert Fraction(f) == scl[i], ("scale not float-representable", N, l, i, scl[i])
            cert[N]["scale"][l - 1, i] = f
    K = len(groups)
    # build substitution matrices
    for N in "AB":
        M, eM = Ms[N]
        kind, grp, scl, gnum, ub, lb = kinds[N]
        nc = M.shape[1]
        S = np.zeros((256, nc + K), dtype=object)
        for i in range(256):
            if kind[i] == 1:
                S[i, :nc] = M[i]
            elif kind[i] == 2:
                S[i, nc + grp[i]] = gnum[i]
        state[N] = (S, eM)
    U = U + newU
    # stats
    ka, kb = kinds["A"][0], kinds["B"][0]
    ga = set(kinds["A"][1][ka == 2]); gb = set(kinds["B"][1][kb == 2])
    print(f"layer {l}: A kinds {np.bincount(ka, minlength=3)}, B kinds {np.bincount(kb, minlength=3)}, groups {K}, A-groups {len(ga)}, B-groups {len(gb)}, shared {len(ga & gb)}, A-only {len(ga - gb)}, B-only {len(gb - ga)}  t={time.time()-t0:.1f}s")
    sa = cert["A"]["scale"][l-1][ka == 2]; sb = cert["B"]["scale"][l-1][kb == 2]
    print("   scale ranges A:", sa.min() if len(sa) else None, sa.max() if len(sa) else None, " B:", sb.min() if len(sb) else None, sb.max() if len(sb) else None)
    info[l] = dict(kinds={N: kinds[N][:2] for N in "AB"}, K=K, groups=groups)

# outputs
ys = {}
for N in "AB":
    S, eS = state[N]
    Wi, bi, e = nets[N][4]
    y = Wi.dot(S)[0]
    y[0] = y[0] + bi[0] * (2 ** eS)
    ys[N] = (y, e + eS)
yA, eA = ys["A"]; yB, eB = ys["B"]
diff = [Fraction(int(a), 2 ** eA) - Fraction(int(b), 2 ** eB) for a, b in zip(yA, yB)]
nzd = [(j, d) for j, d in enumerate(diff) if d != 0]
print("output expression length", len(diff), "nonzero diffs:", len(nzd))
for j, d in nzd[:60]:
    print("  col", j, float(d), " A:", float(Fraction(int(yA[j]), 2 ** eA)), " B:", float(Fraction(int(yB[j]), 2 ** eB)))
np.savez("/work/cert_candidate.npz", a_kind=cert["A"]["kind"], a_group=cert["A"]["group"], a_scale=cert["A"]["scale"],
         b_kind=cert["B"]["kind"], b_group=cert["B"]["group"], b_scale=cert["B"]["scale"])
with open("/work/analysis.pkl", "wb") as f:
    pickle.dump(dict(info=info, U=U, diff=diff, yA=(list(yA), eA), yB=(list(yB), eB)), f)
print("done", time.time() - t0)
