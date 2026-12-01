# WHY: Construct an exact algebraic equivalence certificate using symbolic substitution and interval bounds.
from pathlib import Path
Path("/work/symbolic.py").write_text(r'''
import numpy as np
from fractions import Fraction as F
from math import gcd
import pickle, time
from collections import Counter

data = np.load("/work/original_weights.npz")
weights = {k: np.asarray(v) for k,v in data.items()}
def frac(v):
    return F(float(v))
def combine(w, h, b):
    z = {}
    if b:
        z[-1] = frac(b)
    for a, expr in zip(w, h):
        if a == 0 or not expr:
            continue
        a = frac(a)
        for j, v in expr.items():
            z[j] = z.get(j, F(0)) + a*v
    return {j:v for j,v in z.items() if v}
upper = {}
def bounds(z):
    lo = hi = z.get(-1, F(0))
    for j,v in z.items():
        if j == -1:
            continue
        if j < 16:
            lo -= abs(v)
            hi += abs(v)
        elif v > 0:
            hi += v*upper[j]
        else:
            lo += v*upper[j]
    return lo, hi
def normalize(z):
    den = max((v.denominator for v in z.values()), default=1)
    ints = {j:v.numerator*(den//v.denominator) for j,v in z.items()}
    g = 0
    for v in ints.values():
        g = gcd(g, abs(v))
    if g == 0:
        raise ValueError("zero expression should have been stable")
    key = tuple(sorted((j,v//g) for j,v in ints.items()))
    return key, F(g,den)

cert = {"verdict": np.array([1.], dtype=np.float64), "x":np.zeros(16,dtype=np.float64)}
for n in "ab":
    cert[n+"_kind"] = np.zeros((3,256),dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256),dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256),dtype=np.float64)
prev = {n:[{j:F(1)} for j in range(16)] for n in "AB"}
all_z, all_h, all_bounds, group_e = {}, {}, {}, {}
t0=time.time()
for l in range(1,4):
    groups={}
    new={}
    for n in "AB":
        zs=[]; hs=[]; bs=[]
        for i in range(256):
            z=combine(weights[f"{n}_W{l}"][i], prev[n], weights[f"{n}_b{l}"][i])
            lo,hi=bounds(z)
            zs.append(z); bs.append((lo,hi))
            if hi<=0:
                kind=0
                h={}
            elif lo>=0:
                kind=1
                h=z
            else:
                kind=2
                key,s=normalize(z)
                if key not in groups:
                    k=len(groups)
                    assert k<512
                    groups[key]=k
                    symbol=16+512*(l-1)+k
                    e={j:F(v) for j,v in key}
                    upper[symbol]=max(F(0),bounds(e)[1])
                    group_e[(l,k)]=e
                k=groups[key]
                sf=float(s)
                assert F(sf)==s and 1e-12<=sf<=1e12, (n,l,i,s)
                cert[n.lower()+"_group"][l-1,i]=k
                cert[n.lower()+"_scale"][l-1,i]=sf
                h={16+512*(l-1)+k:s}
            cert[n.lower()+"_kind"][l-1,i]=kind
            hs.append(h)
        new[n]=hs
        all_z[n,l]=zs
        all_h[n,l]=hs
        all_bounds[n,l]=bs
        print(n,l,"kinds",dict(Counter(cert[n.lower()+"_kind"][l-1])),
              "max expression terms", max(map(len,zs)), flush=True)
    prev=new
    print("Layer",l,"shared group count",len(groups),"seconds",time.time()-t0,flush=True)

out={n:combine(weights[f"{n}_W4"][0],prev[n],weights[f"{n}_b4"][0]) for n in "AB"}
diff={j:out["A"].get(j,F(0))-out["B"].get(j,F(0)) for j in set(out["A"])|set(out["B"])}
diff={j:v for j,v in diff.items() if v}
print("Output expression terms:", {n:len(out[n]) for n in "AB"})
print("Exact output difference terms:", len(diff))
print("Difference:", diff)
print("Scale range:", min(cert[n+"_scale"].min() for n in "ab"), max(cert[n+"_scale"].max() for n in "ab"))
np.savez("/work/greedy_cert.npz",**cert)
if not diff:
    np.savez("/work/answer.npz",**cert)
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(z=all_z,h=all_h,bounds=all_bounds,upper=upper,e=group_e,out=out,diff=diff),f)
print("Total symbolic seconds:",time.time()-t0,flush=True)
''')
exec(compile(Path("/work/symbolic.py").read_text(),"/work/symbolic.py","exec"))
