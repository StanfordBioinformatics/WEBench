# WHY: Independently verify the saved certificate against the stated rules using exact Fractions, without evaluating a network.
import numpy as np, time, json
from fractions import Fraction as F

start = time.time()
W = np.load("/work/weights_copy.npz")
C = np.load("/work/answer.npz")
expected = {"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(C.files) == expected
assert C["verdict"].tolist() == [1.]
assert C["x"].shape == (16,) and np.all(np.abs(C["x"]) <= 1)
for name in C.files:
    assert C[name].dtype == np.float64 and np.isfinite(C[name]).all()
for n in "ab":
    for suffix in ("kind","group","scale"):
        assert C[n+"_"+suffix].shape == (3,256)
    assert np.isin(C[n+"_kind"], [0.,1.,2.]).all()
    g = C[n+"_group"]
    assert np.all((g >= 0) & (g <= 511) & (g == np.floor(g)))
    s = C[n+"_scale"]
    assert np.all((s >= 1e-12) & (s <= 1e12))

cache = {}
def rat(v):
    v = float(v)
    if v not in cache:
        cache[v] = F.from_float(v)
    return cache[v]

def affine(row, bias, prev):
    z = {0: rat(bias)}
    for j in np.flatnonzero(row):
        a = rat(row[j])
        for k,v in prev[j].items():
            z[k] = z.get(k,0) + a*v
    return {k:v for k,v in z.items() if v}

bounds = {i:(F(-1),F(1)) for i in range(1,17)}
def interval(z):
    low = high = z.get(0,F(0))
    for k,a in z.items():
        if k == 0:
            continue
        l,u = bounds[k]
        if a > 0:
            low += a*l; high += a*u
        else:
            low += a*u; high += a*l
    return low,high

prev = {n:[{i+1:F(1)} for i in range(16)] for n in "AB"}
summary = []
for layer in range(1,4):
    definitions = {}
    new = {}
    for n in "AB":
        h = []
        for i in range(256):
            z = affine(W[f"{n}_W{layer}"][i], W[f"{n}_b{layer}"][i], prev[n])
            kind = int(C[n.lower()+"_kind"][layer-1,i])
            if kind == 0:
                assert interval(z)[1] <= 0, (n,layer,i,"inactive")
                h.append({})
            elif kind == 1:
                assert interval(z)[0] >= 0, (n,layer,i,"active")
                h.append(z)
            else:
                g = int(C[n.lower()+"_group"][layer-1,i])
                s = rat(C[n.lower()+"_scale"][layer-1,i])
                e = {k:v/s for k,v in z.items()}
                symbol = 17 + 512*(layer-1) + g
                if g not in definitions:
                    definitions[g] = e
                    bounds[symbol] = (F(0),max(F(0),interval(e)[1]))
                else:
                    assert e == definitions[g], (n,layer,i,"proportionality")
                h.append({symbol:s})
        new[n] = h
    prev = new
    summary.append({"layer":layer,"groups":len(definitions)})
    print("Verified layer", layer, "groups", len(definitions),
          "elapsed seconds", round(time.time()-start,3))

outputs = {n:affine(W[f"{n}_W4"][0],W[f"{n}_b4"][0],prev[n]) for n in "AB"}
assert outputs["A"] == outputs["B"], "Output expressions differ"
elapsed = time.time()-start
print("PASS: every interval claim, scale, group equality and output identity verified exactly.")
print("Verification seconds:",round(elapsed,3))
for n in "ab":
    ss=C[n+"_scale"][C[n+"_kind"]==2]
    print(n,"used scale range:",ss.min(),ss.max())
with open("/work/verification.json","w") as f:
    json.dump({"exact_certificate_verified":True,"seconds":elapsed,"layers":summary},f)
