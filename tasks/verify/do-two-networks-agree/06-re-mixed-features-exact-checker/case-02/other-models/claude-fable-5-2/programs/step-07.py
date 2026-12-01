# WHY: (1) What-if analysis: force the perturbed layer-2 pairs into shared groups and check whether layer 3 and the outputs then match exactly (to learn whether the 319 perturbed coefficients are the ONLY algebraic difference). (2) Exact LP over the box: maximum pre-activation of each all-negative "bump" layer-2 unit (concave function of x) to learn which can ever be active. Weight algebra + LP bounding analysis; no network evaluation.
import numpy as np, pickle, time
from fractions import Fraction as F
from collections import defaultdict, Counter
from math import gcd
from scipy.optimize import linprog
t0 = time.time()
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))

def toF(a):
    a = np.asarray(a, dtype=np.float64)
    return [[F(float(v)) for v in row] for row in a.reshape(a.shape[0], -1)]
P = {}
for N in "AB":
    for l in (1, 2, 3, 4):
        P[f"{N}_W{l}"] = toF(W[f"{N}_W{l}"])
        P[f"{N}_b{l}"] = [F(float(v)) for v in np.asarray(W[f"{N}_b{l}"]).ravel()]

def bounds(e):
    lb = ub = e.get('c', F(0))
    for v, c in e.items():
        if v == 'c': continue
        if v[0] == 'x':
            a = abs(c); lb -= a; ub += a
        else:
            t = c * U[(v[1], v[2])]
            if t > 0: ub += t
            else: lb += t
    return lb, ub
def clean(e): return {v: c for v, c in e.items() if c != 0}
def layer_exprs(N, l):
    Wm = P[f"{N}_W{l}"]; bm = P[f"{N}_b{l}"]
    kinds = cert[N]["kind"][l-2]; groups = cert[N]["group"][l-2]; scales = cert[N]["scale"][l-2]
    prev = exprs[N][l-2]
    k1 = [j for j in range(256) if kinds[j] == 1]; k2 = [j for j in range(256) if kinds[j] == 2]
    out = []
    for i in range(len(Wm)):
        e = {'c': bm[i]}; row = Wm[i]
        for j in k2:
            w = row[j]
            if w != 0:
                v = ('g', l-1, groups[j]); e[v] = e.get(v, 0) + w * scales[j]
        for j in k1:
            w = row[j]
            if w != 0:
                for v, c in prev[j].items(): e[v] = e.get(v, 0) + w * c
        out.append(clean(e))
    return out

# ---- (1) force pairing at layer 2
mem2 = info[2]
grpA = cert['A']['group'][1]; grpB = cert['B']['group'][1]; scA = cert['A']['scale'][1]; scB = cert['B']['scale'][1]
forced = 0
for (ia, ib, r, d, dc) in pairs:
    ga = grpA[ia]; gb = grpB[ib]
    sA = scA[ia]; sBrep = scB[ib]
    for i in range(256):
        if cert['B']['kind'][1][i] == 2 and grpB[i] == gb:
            scB[i] = r * sA * (scB[i] / sBrep) if i != ib else None
    scB[ib] = r * sA
    for i in range(256):
        if cert['B']['kind'][1][i] == 2 and grpB[i] == gb:
            grpB[i] = ga; forced += 1
print("forced B units:", forced)
# redo layer 3 grouping
l = 3
keymap = {}; members = defaultdict(list)
for N in "AB":
    ex = layer_exprs(N, l); exprs[N][l-1] = ex
    for i in range(256):
        lb, ub = bounds(ex[i])
        if ub <= 0: cert[N]["kind"][l-1][i] = 0
        elif lb >= 0: cert[N]["kind"][l-1][i] = 1
        else:
            cert[N]["kind"][l-1][i] = 2
            n = sum(abs(c) for c in ex[i].values())
            key = tuple(sorted(((str(v), c / n) for v, c in ex[i].items())))
            if key not in keymap: keymap[key] = len(keymap)
            members[keymap[key]].append((N, i, n))
pat = Counter()
for gid, mem in members.items():
    nA = sum(1 for m in mem if m[0] == 'A'); pat[(nA, len(mem) - nA)] += 1
    n0 = mem[0][2]; ratios = [m[2] / n0 for m in mem]; L = 1
    for r_ in ratios: L = L * r_.denominator // gcd(L, r_.denominator)
    for m, r_ in zip(mem, ratios):
        cert[m[0]]["group"][l-1][m[1]] = gid; cert[m[0]]["scale"][l-1][m[1]] = r_ * L
    N0, i0 = mem[0][0], mem[0][1]; s0 = cert[N0]["scale"][l-1][i0]
    U[(l, gid)] = max(F(0), bounds({v: c / s0 for v, c in exprs[N0][l-1][i0].items()})[1])
print("WHAT-IF layer 3: groups", len(keymap), {N: [cert[N]['kind'][2].count(k) for k in (0, 1, 2)] for N in "AB"}, "pattern:", dict(sorted(pat.items())))
outs = {N: layer_exprs(N, 4)[0] for N in "AB"}
diff = dict(outs['A'])
for v, c in outs['B'].items(): diff[v] = diff.get(v, 0) - c
diff = clean(diff)
print("WHAT-IF output diff nonzero terms:", len(diff), [(v, float(c)) for v, c in list(diff.items())[:20]])
pickle.dump({"cert": cert, "U": U, "exprs": exprs, "members3": dict(members)}, open("/work/state_whatif.pkl", "wb"))
print("t=%.1f" % (time.time() - t0))

# ---- (2) LP: max over box of bump units z = c - sum a_k relu(e_k(x))
S0 = pickle.load(open("/work/state.pkl", "rb"))
ex1 = S0["exprs"]; cert0 = S0["cert"]; info1 = S0["info"][1]
# canonical e[1,k] = z/s of first member
E1w = np.zeros((181, 16)); E1b = np.zeros(181)
for k in range(181):
    N0, i0 = info1[k][0][0], info1[k][0][1]
    s0 = cert0[N0]["scale"][0][i0]
    e = ex1[N0][0][i0]
    for v, c in e.items():
        if v == 'c': E1b[k] = float(c / s0)
        else: E1w[k, v[1]] = float(c / s0)
np.savez("/work/layer1_canon.npz", E1w=E1w, E1b=E1b)
gv = [('g', 1, k) for k in range(181)]
def lp_max(coefs, const):
    # maximize const + sum_k coefs[k]*relu(e_k(x)), coefs<=0 -> concave; LP exact
    a = -np.asarray(coefs)   # a>=0
    cobj = np.concatenate([np.zeros(16), a])     # minimize sum a_k t_k
    A_ub = np.hstack([E1w, -np.eye(181)]); b_ub = -E1b
    bnds = [(-1, 1)] * 16 + [(0, None)] * 181
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    return const - res.fun, res.x[:16], res
results = {}
for N in "AB":
    for i in range(256):
        if cert0[N]['kind'][1][i] != 2: continue
        e = S0["exprs"][N][1][i]
        cs = [float(e.get(v, 0)) for v in gv]
        if max(cs) <= 0 and not any(v != 'c' and v[0] == 'x' for v in e):
            val, xopt, res = lp_max(cs, float(e.get('c', 0)))
            results[(N, i)] = (val, float(e.get('c', 0)), xopt)
vals = sorted([(v[0] / v[1], k) for k, v in results.items()], reverse=True)
print("bump units:", len(results), " alive (max preact > 0):", sum(1 for v in results.values() if v[0] > 1e-9))
print("top max-preact/const ratios:", [(round(a, 4), k) for a, k in vals[:30]])
print("bottom:", [(round(a, 4), k) for a, k in vals[-5:]])
pickle.dump(results, open("/work/bump_lp.pkl", "wb"))
print("t=%.1f" % (time.time() - t0))
