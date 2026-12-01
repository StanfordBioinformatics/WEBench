# WHY: test the hypothesis that the only discrepancy between A and B is the set of layer-2 coefficient deltas: formally identify each B-only layer-2 unit with its aligned A unit (ignoring the deltas) and re-run the exact expression comparison for layer 3 and the output. Pure weight algebra + interval bounds; no network evaluation.
import numpy as np, pickle, time
from math import gcd
from fractions import Fraction
from functools import reduce
t0 = time.time()
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
with open("/work/align2.pkl", "rb") as f:
    AL = pickle.load(f)
L1, L2, groups1, U1, full = D["L1"], D["L2"], D["groups1"], D["U1"], D["full"]
bestA, rat, Delta = AL["bestA"], AL["rat"], AL["Delta"]
NX = 17; K1 = len(groups1)

def to_int_common(arrs):
    e = 0
    while True:
        ok = all(np.all(a * (2.0**e) == np.round(a * (2.0**e))) for a in arrs)
        if ok: break
        e += 1
    outs = []
    for a in arrs:
        s = a * (2.0**e)
        o = np.empty(a.shape, dtype=object)
        for idx, v in np.ndenumerate(s):
            o[idx] = int(v)
        outs.append(o)
    return outs, e
nets = {}
for N in "AB":
    d = {}
    for l in (3, 4):
        (Wi, bi), e = to_int_common([np.asarray(W[f"{N}_W{l}"]), np.asarray(W[f"{N}_b{l}"])])
        d[l] = (Wi, bi, e)
    nets[N] = d

def prim(v):
    g = reduce(gcd, [abs(int(x)) for x in v])
    return tuple(int(x)//g for x in v), g

# layer-2 groups: define from A (kind 2) ; B units: exact match if possible else identified with aligned A unit
MA = L2["A"]["M"]; MB = L2["B"]["M"]; eA = L2["A"]["e"]; eB = L2["B"]["e"]
kA = L2["A"]["kind"]; kB = L2["B"]["kind"]
groups2 = {}; U2 = []
grpA = -np.ones(256, int); sclA = [None]*256
for i in range(256):
    if kA[i] == 2:
        p, g = prim(MA[i])
        if p not in groups2:
            groups2[p] = len(groups2); U2.append(max(Fraction(0), L2["A"]["ub"][i] / g))
        grpA[i] = groups2[p]; sclA[i] = Fraction(g, 2**eA)
grpB = -np.ones(256, int); sclB = [None]*256
n_exact = 0; n_ident = 0; bad = []
for j in range(256):
    if kB[j] == 2:
        p, g = prim(MB[j])
        if p in groups2:
            grpB[j] = groups2[p]; sclB[j] = Fraction(g, 2**eB); n_exact += 1
        else:
            i = int(bestA[j])
            if kA[i] != 2 or j not in rat:
                bad.append(j); continue
            grpB[j] = grpA[i]; sclB[j] = rat[j] * sclA[i]; n_ident += 1
print("B layer2 kind-2: exact", n_exact, "identified", n_ident, "bad", bad)
K2 = len(groups2)
print("K2 (A-defined groups):", K2)
# substitution matrices for layer 2 with common exponent E
E = max(eA, eB) + 40
def build_S(M, eM, kind, grp, scl):
    nc = M.shape[1]
    S = np.zeros((256, nc + K2), dtype=object)
    mult = 2**(E - eM)
    for i in range(256):
        if kind[i] == 1:
            S[i, :nc] = M[i] * mult
        elif kind[i] == 2:
            v = scl[i] * 2**E
            assert v.denominator == 1, v
            S[i, nc + grp[i]] = int(v)
    return S
SA = build_S(MA, eA, kA, grpA, sclA); SB = build_S(MB, eB, kB, grpB, sclB)
Uall = list(U1) + U2
def bounds_row(row):
    c = row[0]; sx = sum(abs(v) for v in row[1:NX])
    up = Fraction(c + sx); lo = Fraction(c - sx)
    for jj in range(NX, len(row)):
        v = row[jj]
        if v > 0: up += v * Uall[jj-NX]
        elif v < 0: lo += v * Uall[jj-NX]
    return up, lo
M3 = {}
for N, S in (("A", SA), ("B", SB)):
    Wi, bi, e = nets[N][3]
    M = Wi.dot(S); M[:, 0] = M[:, 0] + bi * 2**E
    M3[N] = (M, e + E)
groups3 = {}; U3 = []; k3 = {}; g3 = {}; s3 = {}; bnd3 = {}
for N in "AB":
    M, eM = M3[N]
    kind = np.zeros(256, int); grp = -np.ones(256, int); gn = [0]*256
    ubs = []; lbs = []
    for i in range(256):
        up, lo = bounds_row(M[i]); ubs.append(up); lbs.append(lo)
        if up <= 0: kind[i] = 0
        elif lo >= 0: kind[i] = 1
        else:
            kind[i] = 2
            p, g = prim(M[i])
            if p not in groups3:
                groups3[p] = len(groups3); U3.append(max(Fraction(0), up / g))
            grp[i] = groups3[p]; gn[i] = g
    k3[N] = kind; g3[N] = grp; s3[N] = gn; bnd3[N] = (ubs, lbs)
K3 = len(groups3)
ga = set(g3["A"][k3["A"] == 2]); gb = set(g3["B"][k3["B"] == 2])
print("layer 3 under identification: A kinds", np.bincount(k3["A"], minlength=3), "B kinds", np.bincount(k3["B"], minlength=3), "groups", K3, "shared", len(ga & gb), "A-only", len(ga - gb), "B-only", len(gb - ga))
ys = {}
for N in "AB":
    M, eM = M3[N]
    nc = M.shape[1]
    S = np.zeros((256, nc + K3), dtype=object)
    for i in range(256):
        if k3[N][i] == 1: S[i, :nc] = M[i]
        elif k3[N][i] == 2: S[i, nc + g3[N][i]] = s3[N][i]
    Wi, bi, e = nets[N][4]
    y = Wi.dot(S)[0]; y[0] = y[0] + bi[0] * 2**eM
    ys[N] = (y, e + eM)
yA, e_A = ys["A"]; yB, e_B = ys["B"]
diff = [Fraction(int(a), 2**e_A) - Fraction(int(b), 2**e_B) for a, b in zip(yA, yB)]
nz = [(c, float(d)) for c, d in enumerate(diff) if d != 0]
print("output expr length", len(diff), "nonzero diffs", len(nz), nz[:20])
with open("/work/ident3.pkl", "wb") as f:
    pickle.dump(dict(groups2=groups2, U2=U2, grpA=grpA, sclA=sclA, grpB=grpB, sclB=sclB, K2=K2, M3=M3, k3=k3, g3=g3, s3=s3, groups3=groups3, U3=U3, ys=ys, E=E, bnd3=bnd3), f)
print("time", time.time() - t0)
