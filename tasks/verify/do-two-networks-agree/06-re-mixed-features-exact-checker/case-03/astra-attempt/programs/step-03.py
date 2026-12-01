# WHY: Independently verify the saved certificate exactly, without evaluating either network at any input.
import numpy as np, time
from fractions import Fraction as F

start = time.time()
w = dict(np.load("/work/weights.npz"))
ans = dict(np.load("/work/answer.npz"))
bounds = {("x",j):(F(-1),F(1)) for j in range(16)}
H = {n:[{("x",j):F(1)} for j in range(16)] for n in "AB"}

def expression(weights, bias, previous):
    z = {None:F(float(bias))}
    for v,h in zip(weights,previous):
        if v != 0:
            q = F(float(v))
            for k,c in h.items():
                z[k] = z.get(k,F(0)) + q*c
    return {k:c for k,c in z.items() if c}

def interval(z):
    lower = upper = z.get(None,F(0))
    for k,c in z.items():
        if k is None:
            continue
        a,b = bounds[k]
        lower += c*(a if c >= 0 else b)
        upper += c*(b if c >= 0 else a)
    return lower,upper

for layer in range(1,4):
    definitions = {}
    nextH = {}
    for n in "AB":
        prefix = n.lower()+"_"
        units = []
        for i in range(256):
            z = expression(w[f"{n}_W{layer}"][i],w[f"{n}_b{layer}"][i],H[n])
            lower,upper = interval(z)
            kind = int(ans[prefix+"kind"][layer-1,i])
            group = int(ans[prefix+"group"][layer-1,i])
            scale = F(float(ans[prefix+"scale"][layer-1,i]))
            if kind == 0:
                assert upper <= 0, (n,layer,i,"inactive")
                h = {}
            elif kind == 1:
                assert lower >= 0, (n,layer,i,"linear")
                h = z
            else:
                assert kind == 2 and scale > 0
                normalized = {k:c/scale for k,c in z.items()}
                if group in definitions:
                    assert normalized == definitions[group], (n,layer,i,"group")
                else:
                    definitions[group] = normalized
                    _,u = interval(normalized)
                    bounds[("g",layer,group)] = (F(0),max(F(0),u))
                h = {("g",layer,group):scale}
            units.append(h)
        nextH[n] = units
    H = nextH
    print("Verified layer",layer,"with",len(definitions),"shared groups.")

outputs = {n:expression(w[f"{n}_W4"][0],w[f"{n}_b4"][0],H[n]) for n in "AB"}
assert outputs["A"] == outputs["B"]
assert ans["verdict"].tolist() == [1.0]
print("PASS: all interval claims, proportionality claims, and output equality checked exactly.")
print("Elapsed seconds:",time.time()-start)
