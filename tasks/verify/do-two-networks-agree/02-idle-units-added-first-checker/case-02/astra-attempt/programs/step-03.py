# WHY: Independently verify every certificate claim using exact arithmetic on the
# stored dyadic weights; this is algebra over the whole box, not network execution.
import numpy as np
from fractions import Fraction as F

W = dict(np.load("/work/weights.npz"))
C = dict(np.load("/work/certificate.npz"))
for n in ("a", "b"):
    assert np.isin(C[n+"_kind"], [0.,1.,2.]).all()
    assert ((C[n+"_group"] >= 0) & (C[n+"_group"] <= 511)).all()
    assert (C[n+"_group"] == np.floor(C[n+"_group"])).all()
    assert ((C[n+"_scale"] >= 1e-12) & (C[n+"_scale"] <= 1e12)).all()
    print(n, "scale range", C[n+"_scale"].min(), C[n+"_scale"].max())

def affine(row, bias, prev):
    d = {-1: F(float(bias))}
    for j in np.flatnonzero(row):
        w = F(float(row[j]))
        for k, c in prev[j].items():
            d[k] = d.get(k, F(0)) + w*c
    return {k:c for k,c in d.items() if c}

upper = {}
def bounds(d):
    low = high = d.get(-1,F(0))
    for k,c in d.items():
        if k == -1:
            continue
        if k < 16:
            low -= abs(c)
            high += abs(c)
        elif c > 0:
            high += c*upper[k]
        else:
            low += c*upper[k]
    return low,high

H = {n: [{j:F(1)} for j in range(16)] for n in ("A","B")}
refs = {}
matches = 0
inactive_margins = []
active_margins = []

for l in range(1,4):
    for n in ("A","B"):
        new = []
        for i in range(256):
            p = affine(W[f"{n}_W{l}"][i],W[f"{n}_b{l}"][i],H[n])
            low, high = bounds(p)
            kind = int(C[n.lower()+"_kind"][l-1,i])
            if kind == 0:
                assert high <= 0, (n,l,i,"inactive bound",high)
                inactive_margins.append(-high)
                h = {}
            elif kind == 1:
                assert low >= 0, (n,l,i,"active bound",low)
                active_margins.append(low)
                h = p
            else:
                group = int(C[n.lower()+"_group"][l-1,i])
                s = F(float(C[n.lower()+"_scale"][l-1,i]))
                key = 16 + (l-1)*512 + group
                e = {k:c/s for k,c in p.items()}
                if key in refs:
                    assert e == refs[key], (n,l,i,"group expressions not exactly equal")
                    matches += 1
                else:
                    refs[key] = e
                    upper[key] = max(F(0),bounds(e)[1])
                h = {key:s}
            new.append(h)
        H[n] = new
    print("Exact layer",l,"verified")

out = {n:affine(W[f"{n}_W4"][0],W[f"{n}_b4"][0],H[n]) for n in ("A","B")}
assert out["A"] == out["B"], "Exact output expressions differ"
print("Exactly matching repeated group claims:",matches)
print("Inactive units:",len(inactive_margins),"minimum margin:",min(inactive_margins))
print("Active units:",len(active_margins),"minimum margin:",min(active_margins))
print("Output expressions are exactly equal; surviving terms:",len(out["A"]))

np.savez("/work/answer.npz",
         verdict=np.array([1.0],dtype=np.float64),
         x=np.zeros(16,dtype=np.float64),
         **{k:np.asarray(v,dtype=np.float64) for k,v in C.items()})
print("Saved /work/answer.npz")
