# WHY: Independently verify the certificate using exact rational algebra over the
# full domain, then save the required answer arrays. No pointwise evaluation occurs.
import numpy as np
from fractions import Fraction as F

W = dict(np.load("/work/weights.npz"))
C = dict(np.load("/work/candidate_cert.npz"))
K = -1

def frac(v):
    return F.from_float(float(v))

def add_scaled(dst, src, a):
    if not a:
        return
    for j,c in src.items():
        value = dst.get(j, F(0)) + a*c
        if value:
            dst[j] = value
        elif j in dst:
            del dst[j]

def affine_row(weights, inputs, bias):
    e = {}
    if bias:
        e[K] = frac(bias)
    for w,h in zip(weights,inputs):
        if w:
            add_scaled(e,h,frac(w))
    return e

intervals = {i:(F(-1),F(1)) for i in range(16)}

def exact_bounds(e):
    low = high = e.get(K,F(0))
    for j,c in e.items():
        if j == K:
            continue
        a,b = intervals[j]
        low += c*(a if c >= 0 else b)
        high += c*(b if c >= 0 else a)
    return low,high

for N in ("a","b"):
    assert np.all(C[N+"_kind"] == 2)
    assert np.all((C[N+"_group"] >= 0) & (C[N+"_group"] <= 511))
    assert np.all(C[N+"_group"] == np.floor(C[N+"_group"]))
    assert np.all((C[N+"_scale"] >= 1e-12) & (C[N+"_scale"] <= 1e12))

H = {N:[{i:F(1)} for i in range(16)] for N in ("A","B")}
group_counts = []
identities = 0
for layer in range(1,4):
    refs = {}
    for N in ("A","B"):
        out = []
        for i in range(256):
            e = affine_row(W[f"{N}_W{layer}"][i],H[N],W[f"{N}_b{layer}"][i])
            g = int(C[N.lower()+"_group"][layer-1,i])
            s = frac(C[N.lower()+"_scale"][layer-1,i])
            normalized = {j:c/s for j,c in e.items()}
            if g in refs:
                assert normalized == refs[g], (layer,N,i,g)
                identities += 1
            else:
                refs[g] = normalized
                _,u = exact_bounds(normalized)
                intervals[16+(layer-1)*512+g] = (F(0),max(F(0),u))
            out.append({16+(layer-1)*512+g:s})
        H[N] = out
    group_counts.append(len(refs))
    print("Exact verification: layer",layer,"groups",len(refs))

Y = {}
for N in ("A","B"):
    Y[N] = affine_row(W[f"{N}_W4"][0],H[N],W[f"{N}_b4"][0])
assert Y["A"] == Y["B"]
print("All",identities,"non-representative group identities agree exactly.")
print("Output expressions agree exactly;",len(Y["A"]),"nonzero terms.")
print("All comparisons are exact, not tolerance-based.")

answer = dict(verdict=np.array([1.0]), x=np.zeros(16), **C)
expected = {"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(answer) == expected
assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in answer.values())
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
