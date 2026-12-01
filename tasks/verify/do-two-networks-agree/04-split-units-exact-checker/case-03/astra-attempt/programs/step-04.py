# WHY: Independently check every submitted proportionality and output identity exactly, without network evaluation.
import numpy as np
from fractions import Fraction as Q

W = dict(np.load("/work/weights_copy.npz"))
ans = dict(np.load("/work/answer.npz"))
expected = {"verdict":(1,), "x":(16,)}
for n in ("a","b"):
    for field in ("kind","group","scale"):
        expected[n+"_"+field] = (3,256)
assert set(ans) == set(expected)
for k,shape in expected.items():
    assert ans[k].shape == shape and ans[k].dtype == np.float64
    assert np.isfinite(ans[k]).all()
assert ans["verdict"][0] == 1
assert np.all(np.abs(ans["x"]) <= 1)
for n in ("a","b"):
    assert np.all(ans[n+"_kind"] == 2)
    g, s = ans[n+"_group"], ans[n+"_scale"]
    assert np.all((g >= 0) & (g <= 511) & (g == np.floor(g)))
    assert np.all((s >= 1e-12) & (s <= 1e12))

def add(d,k,v):
    d[k] = d.get(k,Q(0)) + v
    if not d[k]:
        del d[k]

upper = {}
definitions = {}
checked = 0
for layer in range(1,4):
    definitions[layer] = {}
    for n in ("A","B"):
        prefix = n.lower()
        for i in range(256):
            z = {}
            add(z, -1, Q(float(W[f"{n}_b{layer}"][i])))
            row = W[f"{n}_W{layer}"][i]
            if layer == 1:
                for j in np.flatnonzero(row):
                    add(z, int(j), Q(float(row[j])))
            else:
                for j in np.flatnonzero(row):
                    group = int(ans[prefix+"_group"][layer-2,j])
                    scale = Q(float(ans[prefix+"_scale"][layer-2,j]))
                    add(z, group, Q(float(row[j]))*scale)
            group = int(ans[prefix+"_group"][layer-1,i])
            scale = Q(float(ans[prefix+"_scale"][layer-1,i]))
            e = {v:c/scale for v,c in z.items()}
            if group in definitions[layer]:
                assert e == definitions[layer][group], (layer,n,i,group)
                checked += 1
            else:
                definitions[layer][group] = e
                ub = e.get(-1,Q(0))
                for v,c in e.items():
                    if v == -1:
                        continue
                    if layer == 1:
                        ub += abs(c)
                    elif c > 0:
                        ub += c*upper[layer-1,v]
                upper[layer,group] = max(Q(0),ub)
    print("Audited layer",layer,"groups",len(definitions[layer]))

out = {}
for n in ("A","B"):
    prefix = n.lower()
    d = {}
    add(d,-1,Q(float(W[n+"_b4"][0])))
    for j in np.flatnonzero(W[n+"_W4"][0]):
        group = int(ans[prefix+"_group"][2,j])
        scale = Q(float(ans[prefix+"_scale"][2,j]))
        add(d,group,Q(float(W[n+"_W4"][0,j]))*scale)
    out[n] = d
assert out["A"] == out["B"]
print("PASS:",checked,"exact proportionality checks; output expressions identical.")
print("No network evaluations performed.")
