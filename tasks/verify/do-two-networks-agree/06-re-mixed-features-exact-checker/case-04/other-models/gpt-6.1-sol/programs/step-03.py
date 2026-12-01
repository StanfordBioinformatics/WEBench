# WHY: Build an exact symbolic certificate using integer arithmetic and interval bounds over the entire box.
import numpy as np, math, pickle, functools
from fractions import Fraction

W = dict(np.load("/work/weights.npz"))

def integerize(a):
    a = np.asarray(a)
    ratios = [float(v).as_integer_ratio() for v in a.flat]
    d = max(q for p,q in ratios)
    z = np.array([p*(d//q) for p,q in ratios], dtype=object).reshape(a.shape)
    return z, d

def preactivation(name, layer, H, dh):
    wi, dw = integerize(W[f"{name}_W{layer}"])
    bi, db = integerize(W[f"{name}_b{layer}"])
    d = max(dw*dh, db)
    P = (wi @ H) * (d//(dw*dh))
    P[:,0] += bi * (d//db)
    return P, d

def bounds(row, uppers):
    lo = hi = int(row[0])
    for c in row[1:17]:
        lo -= abs(c); hi += abs(c)
    for c,u in zip(row[17:], uppers):
        if c > 0: hi += c*u
        elif c < 0: lo += c*u
    return lo, hi

H0 = np.zeros((16,17), dtype=object)
for i in range(16): H0[i,1+i] = 1
Hs = {"A":H0.copy(), "B":H0.copy()}
Ds = {"A":1, "B":1}
cert = {n:{t:np.zeros((3,256), dtype=np.float64) for t in ("kind","group","scale")} for n in ("A","B")}
for n in cert: cert[n]["scale"][:] = 1
uppers = []
layers = []
for l in (1,2,3):
    Ps, dps, kinds, group_ids, gcds = {}, {}, {}, {}, {}
    groups = {}
    es = []
    us = []
    cols = Hs["A"].shape[1]
    for n in ("A","B"):
        P,d = preactivation(n,l,Hs[n],Ds[n])
        Ps[n], dps[n] = P,d
        kinds[n], group_ids[n], gcds[n] = [], [], []
        for i,row in enumerate(P):
            lo,hi = bounds(row,uppers)
            g,k,c = 0,0,0
            if hi <= 0: kind = 0
            elif lo >= 0: kind = 1
            else:
                kind = 2
                c = functools.reduce(math.gcd, (abs(int(v)) for v in row), 0)
                key = tuple(int(v)//c for v in row)
                if key not in groups:
                    groups[key] = len(groups)
                    es.append(key)
                    us.append(int(hi)//c)
                k = groups[key]
                s = float(Fraction(c,d))
                assert Fraction(s) == Fraction(c,d), ("scale not exact",n,l,i)
                assert 1e-12 <= s <= 1e12
                cert[n]["group"][l-1,i] = k
                cert[n]["scale"][l-1,i] = s
            kinds[n].append(kind)
            group_ids[n].append(k)
            gcds[n].append(c)
            cert[n]["kind"][l-1,i] = kind
        print("layer",l,n,"kinds",np.bincount(kinds[n],minlength=3).tolist(),"denominator",d)
    print("layer",l,"groups",len(groups),"u range",(min(us) if us else 0,max(us) if us else 0))
    assert len(groups) <= 512
    for n in ("A","B"):
        H = np.zeros((256,cols+len(groups)),dtype=object)
        for i,kind in enumerate(kinds[n]):
            if kind == 1: H[i,:cols] = Ps[n][i]
            elif kind == 2: H[i,cols+group_ids[n][i]] = gcds[n][i]
        Hs[n], Ds[n] = H,dps[n]
    layers.append(dict(Ps=Ps,dps=dps,kinds=kinds,group_ids=group_ids,gcds=gcds,es=es,us=us,cols=cols))
    uppers.extend(us)

out = {}
for n in ("A","B"):
    out[n] = preactivation(n,4,Hs[n],Ds[n])
pa,da = out["A"]
pb,db = out["B"]
d = max(da,db)
res = (pa*(d//da)-pb*(d//db))[0]
nz = [(j,int(v)) for j,v in enumerate(res) if v]
print("symbolic output residual:",len(nz),"nonzero coefficients; denominator",d)
print("residual entries:",nz[:80])
ans = dict(verdict=np.array([float(not nz)]), x=np.zeros(16))
for n in ("A","B"):
    for t in ("kind","group","scale"):
        ans[n.lower()+"_"+t] = cert[n][t]
np.savez("/work/answer.npz",**ans)
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(layers=layers,uppers=uppers,Hs=Hs,Ds=Ds,out=out,res=res,resden=d,cert=cert),f)
print("Saved symbolic analysis and provisional answer.")
