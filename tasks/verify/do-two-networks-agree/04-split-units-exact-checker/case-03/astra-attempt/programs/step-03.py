# WHY: Build the specified certificate by exact rational algebra and whole-box interval bounds.
import numpy as np, math, pickle, time
from fractions import Fraction as F
from collections import Counter
from pathlib import Path

script = r'''
import numpy as np, math, pickle, time
from fractions import Fraction as F
from collections import Counter
W = dict(np.load("/work/weights_copy.npz"))
T0 = time.time()
def frac(v):
    return F(float(v))
def add_scaled(dst, src, c):
    for v, a in src.items():
        t = dst.get(v, F(0)) + c*a
        if t:
            dst[v] = t
        elif v in dst:
            del dst[v]
def linear(row, bias, prev):
    z = {}
    if bias:
        z[-1] = frac(bias)
    for j in np.flatnonzero(row):
        add_scaled(z, prev[j], frac(row[j]))
    return z
bounds = {i: (F(-1), F(1)) for i in range(16)}
def interval(z):
    lo = hi = z.get(-1, F(0))
    for v, a in z.items():
        if v == -1:
            continue
        l, u = bounds[v]
        if a >= 0:
            lo += a*l; hi += a*u
        else:
            lo += a*u; hi += a*l
    return lo, hi
def primitive(z):
    den = max(a.denominator for a in z.values())
    ints = [(v, a.numerator*(den//a.denominator)) for v,a in sorted(z.items())]
    g = math.gcd(*(abs(a) for v,a in ints))
    return tuple((v,a//g) for v,a in ints), F(g, den)
def pow2(n):
    return F(2**n) if n >= 0 else F(1, 2**(-n))
def floorlog2(q):
    n = q.numerator.bit_length() - q.denominator.bit_length()
    if q < pow2(n):
        n -= 1
    return n

cert = {}
for n in "AB":
    cert[n+"_kind"] = np.zeros((3,256), np.float64)
    cert[n+"_group"] = np.zeros((3,256), np.float64)
    cert[n+"_scale"] = np.ones((3,256), np.float64)
prev = {n: [{i:F(1)} for i in range(16)] for n in "AB"}
layers = []
for l in range(1,4):
    signatures = {}
    groups = []
    preacts = {}
    reps = {}
    for n in "AB":
        preacts[n] = []
        reps[n] = []
        for i in range(256):
            z = linear(W[f"{n}_W{l}"][i], W[f"{n}_b{l}"][i], prev[n])
            preacts[n].append(z)
            lo, hi = interval(z)
            if hi <= 0:
                kind, rep = 0, {}
            elif lo >= 0:
                kind, rep = 1, z
            else:
                kind = 2
                key, f = primitive(z)
                if key not in signatures:
                    k = len(groups)
                    signatures[key] = k
                    base = pow2(floorlog2(f))
                    e = {v:F(a)*base for v,a in key}
                    _, u = interval(e)
                    groups.append({"e":e, "base":base, "u":max(F(0),u), "units":[]})
                    bounds[16+(l-1)*512+k] = (F(0),max(F(0),u))
                k = signatures[key]
                s = f/groups[k]["base"]
                sf = float(s)
                assert F(sf) == s and 1e-12 <= sf <= 1e12, (l,n,i,s)
                groups[k]["units"].append((n,i,s))
                cert[n+"_group"][l-1,i] = k
                cert[n+"_scale"][l-1,i] = sf
                rep = {16+(l-1)*512+k:s}
            cert[n+"_kind"][l-1,i] = kind
            reps[n].append(rep)
    for n in "AB":
        print("layer",l,n,"kinds",dict(Counter(cert[n+"_kind"][l-1])))
    print("groups",len(groups),"network membership",
          dict(Counter("".join(sorted(set(n for n,i,s in g["units"]))) for g in groups)),
          "elapsed",round(time.time()-T0,2),flush=True)
    layers.append({"preacts":preacts, "reps":reps, "groups":groups})
    prev = reps
outputs = {n:linear(W[f"{n}_W4"][0],W[f"{n}_b4"][0],prev[n]) for n in "AB"}
diff = dict(outputs["A"])
add_scaled(diff, outputs["B"], F(-1))
print("Output expression sizes", {n:len(v) for n,v in outputs.items()})
print("Difference terms",len(diff))
for v,a in sorted(diff.items()):
    print("  variable",v,"coefficient",a)
pickle.dump({"cert":cert,"layers":layers,"bounds":bounds,"outputs":outputs,"diff":diff},
            open("/work/algebra.pkl","wb"))
if not diff:
    answer = {"verdict":np.ones(1), "x":np.zeros(16)}
    for n in "AB":
        for field in ("kind","group","scale"):
            answer[n.lower()+"_"+field] = cert[n+"_"+field]
    np.savez("/work/answer.npz", **answer)
    print("Exact symbolic equality; certificate written.")
'''
Path("/work/canonicalize.py").write_text(script)
exec(compile(script, "/work/canonicalize.py", "exec"))
