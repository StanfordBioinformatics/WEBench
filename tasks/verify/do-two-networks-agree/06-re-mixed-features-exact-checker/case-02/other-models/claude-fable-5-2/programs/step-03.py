# WHY: Build the candidate certificate layer by layer in exact rational arithmetic (expressions in x and g-variables, interval bounds as the grader defines them), classify units, group proportional unstable units across A and B, and compare the final output expressions. Pure weight/interval analysis; no network is evaluated.
import numpy as np, pickle, time
from fractions import Fraction as F
from collections import defaultdict
from math import gcd

t0 = time.time()
def toF(a):
    a = np.asarray(a, dtype=np.float64)
    return [[F(float(v)) for v in row] for row in a.reshape(a.shape[0], -1)]

P = {}
for N in "AB":
    for l in (1, 2, 3, 4):
        P[f"{N}_W{l}"] = toF(W[f"{N}_W{l}"])
        P[f"{N}_b{l}"] = [F(float(v)) for v in np.asarray(W[f"{N}_b{l}"]).ravel()]

# expression: dict var -> Fraction ; var 'c' const, ('x',i), ('g',l,k)
U = {}  # upper bounds of g vars: (l,k) -> Fraction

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

def add_scaled(dst, src, w):
    for v, c in src.items():
        nv = dst.get(v, 0) + w * c
        dst[v] = nv

def clean(e):
    return {v: c for v, c in e.items() if c != 0}

cert = {N: {"kind": [[None]*256 for _ in range(3)], "group": [[0]*256 for _ in range(3)], "scale": [[F(1)]*256 for _ in range(3)]} for N in "AB"}
exprs = {N: [None]*4 for N in "AB"}   # exprs[N][l-1][i] = preactivation expression
info = {}

def layer_exprs(N, l):
    Wm = P[f"{N}_W{l}"]; bm = P[f"{N}_b{l}"]
    out = []
    if l == 1:
        for i in range(len(Wm)):
            e = {'c': bm[i]}
            for j in range(16):
                if Wm[i][j] != 0: e[('x', j)] = Wm[i][j]
            out.append(clean(e))
        return out
    kinds = cert[N]["kind"][l-2]; groups = cert[N]["group"][l-2]; scales = cert[N]["scale"][l-2]
    prev = exprs[N][l-2]
    k1 = [j for j in range(256) if kinds[j] == 1]
    k2 = [j for j in range(256) if kinds[j] == 2]
    for i in range(len(Wm)):
        e = {'c': bm[i]}
        row = Wm[i]
        for j in k2:
            w = row[j]
            if w != 0:
                v = ('g', l-1, groups[j])
                e[v] = e.get(v, 0) + w * scales[j]
        for j in k1:
            w = row[j]
            if w != 0:
                add_scaled(e, prev[j], w)
        out.append(clean(e))
    return out

def is_float(fr):
    try:
        return F(float(fr)) == fr
    except OverflowError:
        return False

for l in (1, 2, 3):
    keymap = {}   # canonical key -> group id
    members = defaultdict(list)
    for N in "AB":
        ex = layer_exprs(N, l)
        exprs[N][l-1] = ex
        for i in range(256):
            lb, ub = bounds(ex[i])
            if ub <= 0: cert[N]["kind"][l-1][i] = 0
            elif lb >= 0: cert[N]["kind"][l-1][i] = 1
            else:
                cert[N]["kind"][l-1][i] = 2
                n = sum(abs(c) for c in ex[i].values())
                key = tuple(sorted(((str(v), c / n) for v, c in ex[i].items())))
                if key not in keymap:
                    keymap[key] = len(keymap)
                gid = keymap[key]
                members[gid].append((N, i, n, lb, ub))
    print(f"layer {l}: groups={len(keymap)}", {N: [cert[N]['kind'][l-1].count(k) for k in (0,1,2)] for N in "AB"}, "t=%.1f" % (time.time()-t0))
    assert len(keymap) <= 512
    pat = defaultdict(int)
    for gid, mem in members.items():
        nA = sum(1 for m in mem if m[0] == 'A'); nB = len(mem) - nA
        pat[(nA, nB)] += 1
        # scales: s_i = n_i / n_first * L
        n0 = mem[0][2]
        ratios = [m[2] / n0 for m in mem]
        L = 1
        for r in ratios:
            L = L * r.denominator // gcd(L, r.denominator)
        for m, r in zip(mem, ratios):
            s = r * L
            assert is_float(s) and F(1, 10**12) <= s <= 10**12, (l, gid, s)
            cert[m[0]]["group"][l-1][m[1]] = gid
            cert[m[0]]["scale"][l-1][m[1]] = s
        # define e and U from first member (A before B, index order holds by construction)
        N0, i0 = mem[0][0], mem[0][1]
        s0 = cert[N0]["scale"][l-1][i0]
        e0 = {v: c / s0 for v, c in exprs[N0][l-1][i0].items()}
        lb0, ub0 = bounds(e0)
        U[(l, gid)] = max(F(0), ub0)
        # verify proportionality exactly
        for m in mem[1:]:
            s1 = cert[m[0]]["scale"][l-1][m[1]]
            z1 = exprs[m[0]][l-1][m[1]]
            z0 = exprs[N0][l-1][i0]
            assert set(z1) == set(z0) and all(s0 * z1[v] == s1 * z0[v] for v in z0)
    print("   pattern (nA,nB)->count:", dict(sorted(pat.items())))
    info[l] = {gid: [(m[0], m[1], float(m[3]), float(m[4])) for m in mem] for gid, mem in members.items()}
    # margins
    for N in "AB":
        ex = exprs[N][l-1]
        bb = [bounds(ex[i]) for i in range(256)]
        dead = sorted([(float(bb[i][1]), i) for i in range(256) if cert[N]['kind'][l-1][i] == 0], reverse=True)[:6]
        act = sorted([(float(bb[i][0]), i) for i in range(256) if cert[N]['kind'][l-1][i] == 1])[:6]
        print("   ", N, "dead closest ub:", dead, " active smallest lb:", act)

# output expressions
outs = {}
for N in "AB":
    outs[N] = layer_exprs(N, 4)[0]
diff = dict(outs["A"])
add_scaled(diff, outs["B"], F(-1))
diff = clean(diff)
print("output expr sizes:", len(outs["A"]), len(outs["B"]), "diff nonzero terms:", len(diff))
for v, c in list(diff.items())[:60]:
    extra = ""
    if v != 'c' and v[0] == 'g':
        extra = " U=%.6g members=%s" % (float(U[(v[1], v[2])]), info[v[1]][v[2]])
    print("  ", v, float(c), extra)
pickle.dump({"cert": cert, "U": U, "info": info, "diff": diff, "outs": outs, "exprs": exprs}, open("/work/state.pkl", "wb"))
print("total time %.1f" % (time.time()-t0))
