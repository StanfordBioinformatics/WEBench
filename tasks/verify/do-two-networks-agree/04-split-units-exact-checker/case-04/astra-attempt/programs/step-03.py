# WHY: Construct the prescribed certificate using exact integer affine algebra over the full box.
import numpy as np
from pathlib import Path
np.savez("/work/weights.npz", **W)
script = r'''
import numpy as np, math, pickle, time
from functools import reduce
from fractions import Fraction
t0 = time.time()
f = np.load("/work/weights.npz")
D = max(float(v).as_integer_ratio()[1] for name in f.files for v in np.unique(f[name]))
Q = {}
for name in f.files:
    a = f[name]
    vals = []
    for v in a.flat:
        p,q = float(v).as_integer_ratio()
        vals.append(p*(D//q))
    Q[name] = np.array(vals, dtype=object).reshape(a.shape)
print("Common weight denominator:", D, flush=True)
cert = {}
for n in "AB":
    cert[n] = dict(kind=np.zeros((3,256)), group=np.zeros((3,256)), scale=np.ones((3,256)))
H = {n: np.pad(np.eye(16, dtype=object), ((0,0),(1,0))) for n in "AB"}
P = 1
ubs = [None]*17
history = []
for layer in range(1,4):
    m = len(ubs)
    newP = D*P
    groups = {}
    canonical = []
    newubs = []
    Zs, records = {}, {}
    for n in "AB":
        Z = Q[f"{n}_W{layer}"] @ H[n]
        Z[:,0] += Q[f"{n}_b{layer}"]*P
        Zs[n] = Z
        records[n] = []
        for i,z in enumerate(Z):
            radius = sum(abs(v) for v in z[1:17])
            lo = z[0]-radius
            hi = z[0]+radius
            for v,u in zip(z[17:],ubs[17:]):
                if v < 0: lo += v*u
                elif v > 0: hi += v*u
            if hi <= 0:
                kind = 0
                records[n].append((0,None,None,lo,hi))
            elif lo >= 0:
                kind = 1
                records[n].append((1,None,None,lo,hi))
            else:
                kind = 2
                g = reduce(math.gcd, (abs(int(v)) for v in z if v))
                key = tuple(int(v)//g for v in z)
                if key not in groups:
                    groups[key] = len(groups)
                    canonical.append(key)
                    assert hi % g == 0
                    newubs.append(max(0,hi//g))
                k = groups[key]
                scale = float(Fraction(g,newP))
                assert Fraction.from_float(scale) == Fraction(g,newP)
                assert 1e-12 <= scale <= 1e12
                cert[n]["group"][layer-1,i] = k
                cert[n]["scale"][layer-1,i] = scale
                records[n].append((2,k,g,lo,hi))
            cert[n]["kind"][layer-1,i] = kind
    H = {}
    for n in "AB":
        H[n] = np.zeros((256,m+len(groups)), dtype=object)
        for i,(kind,k,g,lo,hi) in enumerate(records[n]):
            if kind == 1:
                H[n][i,:m] = Zs[n][i]
            elif kind == 2:
                H[n][i,m+k] = g
    print("Layer",layer,"groups",len(groups),"kinds",
          {n:np.bincount(cert[n]["kind"][layer-1].astype(int),minlength=3).tolist() for n in "AB"},
          "variables",m+len(groups)-1,"seconds",round(time.time()-t0,2),flush=True)
    assert len(groups) <= 512
    history.append(dict(m=m, P=newP, Z=Zs, records=records,
                        canonical=canonical, upper=newubs, H=H))
    ubs.extend(newubs)
    P = newP
Y = {}
for n in "AB":
    Y[n] = Q[f"{n}_W4"] @ H[n]
    Y[n][0,0] += Q[f"{n}_b4"][0]*P
diff = Y["A"]-Y["B"]
nonzero = [(i,int(v)) for i,v in enumerate(diff[0]) if v]
print("Output denominator",D*P,"difference nonzeros",nonzero,flush=True)
out = dict(verdict=np.array([1.]),x=np.zeros(16))
for n in "AB":
    for key in ("kind","group","scale"):
        out[f"{n.lower()}_{key}"] = cert[n][key]
np.savez("/work/algebra_candidate.npz",**out)
with open("/work/algebra_state.pkl","wb") as h:
    pickle.dump(dict(D=D,Q=Q,cert=cert,history=history,ubs=ubs,Y=Y,diff=diff),h)
print("Algebraic identity:",not nonzero,"total seconds",time.time()-t0)
'''
Path("/work/algebra.py").write_text(script)
exec(compile(script, "/work/algebra.py", "exec"))
