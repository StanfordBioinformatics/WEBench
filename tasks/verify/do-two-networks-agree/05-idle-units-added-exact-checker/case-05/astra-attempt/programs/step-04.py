# WHY: Independently verify the saved certificate against the exact stated algebraic rules.
import numpy as np, time, hashlib
from fractions import Fraction as Q

start = time.time()
w = np.load("/work/weights.npz")
c = np.load("/work/answer.npz")
expected = {"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(c.files) == expected
assert all(c[k].dtype == np.float64 for k in c.files)
assert c["verdict"].shape == (1,) and c["verdict"][0] == 1
assert c["x"].shape == (16,) and np.all(np.abs(c["x"]) <= 1)
for n in ("a","b"):
    for p in ("kind","group","scale"):
        assert c[n+"_"+p].shape == (3,256)
    assert np.all(np.isin(c[n+"_kind"], [0.,1.,2.]))
    assert np.all((c[n+"_group"] >= 0) & (c[n+"_group"] <= 511))
    assert np.all(c[n+"_group"] == np.floor(c[n+"_group"]))
    assert np.all((c[n+"_scale"] >= 1e-12) & (c[n+"_scale"] <= 1e12))

# Key -1 denotes the constant; input keys are 0..15.
ranges = {i:(Q(-1),Q(1)) for i in range(16)}
representatives = {}
hidden = {n:[{i:Q(1)} for i in range(16)] for n in ("A","B")}

def expression(row, bias, previous):
    result = {-1:Q(float(bias))}
    for value, source in zip(row, previous):
        coefficient = Q(float(value))
        if coefficient:
            for key, term in source.items():
                result[key] = result.get(key,Q(0)) + coefficient*term
    return {k:v for k,v in result.items() if v}

def interval(expression):
    lower = upper = expression.get(-1,Q(0))
    for key, coefficient in expression.items():
        if key == -1: continue
        left, right = ranges[key]
        terms = (coefficient*left, coefficient*right)
        lower += min(terms)
        upper += max(terms)
    return lower, upper

counts = [0,0,0]
for layer in range(1,4):
    following = {}
    for n in ("A","B"):
        tag = n.lower()
        following[n] = []
        for i in range(256):
            z = expression(w[f"{n}_W{layer}"][i], w[f"{n}_b{layer}"][i], hidden[n])
            kind = int(c[tag+"_kind"][layer-1,i])
            counts[kind] += 1
            if kind == 0:
                assert interval(z)[1] <= 0, (n,layer,i,"kind 0")
                h = {}
            elif kind == 1:
                assert interval(z)[0] >= 0, (n,layer,i,"kind 1")
                h = z
            else:
                group = int(c[tag+"_group"][layer-1,i])
                scale = Q(float(c[tag+"_scale"][layer-1,i]))
                normalized = {k:v/scale for k,v in z.items()}
                key = (layer,group)
                variable = 16 + (layer-1)*512 + group
                if key in representatives:
                    assert normalized == representatives[key], (n,layer,i,"group mismatch")
                else:
                    representatives[key] = normalized
                    upper = max(Q(0),interval(normalized)[1])
                    ranges[variable] = (Q(0),upper)
                h = {variable:scale}
            following[n].append(h)
    hidden = following

out_a = expression(w["A_W4"][0],w["A_b4"][0],hidden["A"])
out_b = expression(w["B_W4"][0],w["B_b4"][0],hidden["B"])
assert out_a == out_b
print("EXACT CERTIFICATE VERIFIED")
print("Verified units by kind:", counts)
print("Shared groups by layer:",
      [sum(l == layer for l,g in representatives) for layer in range(1,4)])
print("Identical final expressions; terms:", len(out_a))
print("Verification seconds:", round(time.time()-start,3))
print("Answer SHA256:", hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
