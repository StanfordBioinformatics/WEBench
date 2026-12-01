# WHY: diagnose the layer-2 mismatch from the exact symbolic expressions: pair A-only and B-only layer-2 expressions by their g-part (up to positive scale) and print how they differ (x-part / const / few g columns). Pure weight algebra, no network evaluation.
import numpy as np, time, pickle
from math import gcd
from fractions import Fraction
from functools import reduce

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

NX = 17
nets = {}
for N in "AB":
    d = {}
    for l in (1, 2, 3, 4):
        (Wi, bi), e = to_int_common([np.asarray(W[f"{N}_W{l}"]), np.asarray(W[f"{N}_b{l}"])])
        d[l] = (Wi, bi, e)
    nets[N] = d

# ---- layer 1
L1 = {}
groups1 = {}
U1 = []
for N in "AB":
    Wi, bi, e = nets[N][1]
    M = np.empty((256, NX), dtype=object)
    M[:, 0] = bi; M[:, 1:] = Wi
    kind = np.zeros(256, int); grp = -np.ones(256, int); gnum = [0]*256
    for i in range(256):
        c = M[i, 0]; sx = sum(abs(v) for v in M[i, 1:])
        ub = c + sx; lb = c - sx
        if ub <= 0: kind[i] = 0
        elif lb >= 0: kind[i] = 1
        else:
            kind[i] = 2
            g = reduce(gcd, [abs(int(v)) for v in M[i]])
            p = tuple(int(v)//g for v in M[i])
            if p not in groups1:
                groups1[p] = len(groups1); U1.append(Fraction(ub, g))
            grp[i] = groups1[p]; gnum[i] = g
    L1[N] = dict(M=M, e=e, kind=kind, grp=grp, gnum=gnum)
K1 = len(groups1)
print("K1", K1)
for N in "AB":
    d = L1[N]
    print(N, "layer1 kind1 units:", np.where(d["kind"] == 1)[0].tolist())
    print(N, "layer1 kind0 units:", np.where(d["kind"] == 0)[0].tolist())
    # group multiplicities
    cnt = np.bincount(d["grp"][d["kind"] == 2], minlength=K1)
    print(N, "group multiplicity histogram:", np.bincount(cnt))

# ---- layer 2 expressions
L2 = {}
for N in "AB":
    d = L1[N]
    S = np.zeros((256, NX + K1), dtype=object)
    for i in range(256):
        if d["kind"][i] == 1: S[i, :NX] = d["M"][i]
        elif d["kind"][i] == 2: S[i, NX + d["grp"][i]] = d["gnum"][i]
    Wi, bi, e = nets[N][2]
    M = Wi.dot(S); M[:, 0] = M[:, 0] + bi * 2**d["e"]
    L2[N] = dict(M=M, e=e + d["e"])
    # bounds
    ub = []; lb = []
    for i in range(256):
        row = M[i]
        c = row[0]; sx = sum(abs(v) for v in row[1:NX])
        up = Fraction(c + sx); lo = Fraction(c - sx)
        for j in range(NX, NX + K1):
            v = row[j]
            if v > 0: up += v * U1[j-NX]
            elif v < 0: lo += v * U1[j-NX]
        ub.append(up); lb.append(lo)
    L2[N]["ub"] = ub; L2[N]["lb"] = lb
    kind = np.array([0 if ub[i] <= 0 else (1 if lb[i] >= 0 else 2) for i in range(256)])
    L2[N]["kind"] = kind

def prim(v):
    g = reduce(gcd, [abs(int(x)) for x in v])
    if g == 0: return tuple(0 for _ in v), 0
    return tuple(int(x)//g for x in v), g

# full-vector primitive and g-part primitive
full = {}; gpart = {}
for N in "AB":
    M = L2[N]["M"]
    full[N] = [prim(M[i])[0] for i in range(256)]
    gpart[N] = [prim(M[i, NX:])[0] for i in range(256)]
setA = set(full["A"][i] for i in range(256) if L2["A"]["kind"][i] == 2)
setB = set(full["B"][i] for i in range(256) if L2["B"]["kind"][i] == 2)
print("layer2 kind2 distinct: A", len(setA), "B", len(setB), "shared", len(setA & setB))
# g-part matching
gA = {}
for i in range(256):
    gA.setdefault(gpart["A"][i], []).append(i)
gB = {}
for i in range(256):
    gB.setdefault(gpart["B"][i], []).append(i)
print("distinct g-parts: A", len(gA), "B", len(gB), "shared", len(set(gA) & set(gB)))
# For units in A whose full vector isn't shared: does its g-part appear in B?
unm = [i for i in range(256) if L2["A"]["kind"][i] == 2 and full["A"][i] not in setB]
print("A unmatched units:", len(unm))
cnt_gmatch = 0
shown = 0
for i in unm:
    if gpart["A"][i] in gB:
        cnt_gmatch += 1
        j = gB[gpart["A"][i]][0]
        if shown < 6:
            shown += 1
            MA = L2["A"]["M"][i]; MB = L2["B"]["M"][j]
            # scale ratio from g-part
            ga = reduce(gcd, [abs(int(x)) for x in MA[NX:]]); gb = reduce(gcd, [abs(int(x)) for x in MB[NX:]])
            print(f" A unit {i} ~ B unit {j} (kindB {L2['B']['kind'][j]}): g-part equal up to scale; x-part A/ga vs B/gb:")
            print("   A:", [float(Fraction(int(v), ga)) for v in MA[:NX]])
            print("   B:", [float(Fraction(int(v), gb)) for v in MB[:NX]])
            print("   bounds A:", float(L2['A']['lb'][i]/ga), float(L2['A']['ub'][i]/ga), " B:", float(L2['B']['lb'][j]/gb), float(L2['B']['ub'][j]/gb))
print("of which g-part found in B:", cnt_gmatch)
# kind distributions for layer 2
for N in "AB":
    print(N, "layer2 kinds:", np.bincount(L2[N]["kind"], minlength=3), "kind1:", np.where(L2[N]["kind"]==1)[0].tolist(), "kind0:", np.where(L2[N]["kind"]==0)[0].tolist())
with open("/work/l12.pkl", "wb") as f:
    pickle.dump(dict(L1=L1, L2=L2, groups1=groups1, U1=U1, full=full, gpart=gpart), f)
