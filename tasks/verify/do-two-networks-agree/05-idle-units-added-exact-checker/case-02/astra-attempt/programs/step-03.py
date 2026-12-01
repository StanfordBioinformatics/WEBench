# WHY: Independently verify the equality certificate with exact rational affine expressions.
import numpy as np, time, json
from fractions import Fraction as F

W = dict(np.load("/work/weights_copy.npz"))
C = dict(np.load("/work/answer.npz"))
start = time.time()
def rational(v):
    return F.from_float(float(v))
def affine_row(weights, bias, previous):
    z = {0:rational(bias)}
    for w,h in zip(weights,previous):
        if w == 0:
            continue
        w = rational(w)
        for k,c in h.items():
            z[k] = z.get(k,F(0)) + w*c
    return {k:c for k,c in z.items() if c}
intervals = {j:(F(-1),F(1)) for j in range(1,17)}
def bounds(z):
    lo = hi = z.get(0,F(0))
    for k,c in z.items():
        if k == 0:
            continue
        a,b = intervals[k]
        if c >= 0:
            lo += c*a
            hi += c*b
        else:
            lo += c*b
            hi += c*a
    return lo,hi
previous = {n:[{j+1:F(1)} for j in range(16)] for n in ("A","B")}
definitions = {}
claims = [0,0,0]
for layer in range(1,4):
    current = {}
    for n in ("A","B"):
        current[n] = []
        prefix = n.lower()
        for i in range(256):
            z = affine_row(W[f"{n}_W{layer}"][i],W[f"{n}_b{layer}"][i],previous[n])
            kind = int(C[prefix+"_kind"][layer-1,i])
            group = int(C[prefix+"_group"][layer-1,i])
            s = rational(C[prefix+"_scale"][layer-1,i])
            lo,hi = bounds(z)
            claims[kind] += 1
            if kind == 0:
                assert hi <= 0, (layer,n,i,"dead bound")
                h = {}
            elif kind == 1:
                assert lo >= 0, (layer,n,i,"active bound")
                h = z
            elif kind == 2:
                key = (layer,group)
                e = {k:c/s for k,c in z.items()}
                variable = 17+(layer-1)*512+group
                if key in definitions:
                    assert e == definitions[key], (layer,n,i,"group equality")
                else:
                    definitions[key] = e
                    intervals[variable] = (F(0),max(F(0),bounds(e)[1]))
                h = {variable:s}
            else:
                raise AssertionError("invalid kind")
            current[n].append(h)
    previous = current
    print("Layer",layer,"all 512 unit claims verified; elapsed",round(time.time()-start,2),"s")
output_exprs = {}
for n in ("A","B"):
    output_exprs[n] = affine_row(W[f"{n}_W4"][0],W[f"{n}_b4"][0],previous[n])
assert output_exprs["A"] == output_exprs["B"]
report = dict(exact_certificate_verified=True, claims_by_kind=claims,
              groups=len(definitions), output_terms=len(output_exprs["A"]),
              seconds=time.time()-start, network_evaluations=0)
print(report)
for n in ("a","b"):
    print(n,"scale range",float(C[n+"_scale"].min()),float(C[n+"_scale"].max()))
with open("/work/verification.json","w") as f:
    json.dump(report,f,indent=2)
