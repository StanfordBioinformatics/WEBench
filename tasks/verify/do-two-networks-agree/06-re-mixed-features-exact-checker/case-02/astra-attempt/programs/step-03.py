# WHY: Construct the requested certificate using exact symbolic algebra and box bounds, not point evaluations.
import numpy as np, math, pickle, time
from pathlib import Path

script = r'''
import numpy as np, math, pickle, time
from functools import reduce

W = dict(np.load("/work/weights_copy.npz"))
nets = ["A", "B"]
cert = {n: {"kind": np.zeros((3,256)), "group": np.zeros((3,256)),
            "scale": np.ones((3,256))} for n in nets}
variables = [("constant",), *[("x",i) for i in range(16)]]
upper = [1] + [1]*16
H = {n: np.eye(17, dtype=np.int64)[1:] for n in nets}
den = 1
history = []
groups_all = []
def dyadic_den(a):
    return max(float(v).as_integer_ratio()[1] for v in a.ravel())
def integerize(a,d):
    flat = [float(v).as_integer_ratio() for v in a.ravel()]
    vals = [p*(d//q) for p,q in flat]
    typ = np.int64 if max(map(abs,vals), default=0) < 2**62 else object
    return np.array(vals,dtype=typ).reshape(a.shape)
def matmul_exact(a,b):
    # This conservative estimate also bounds every intermediate partial sum.
    bound = max(sum(abs(int(v)) for v in r) for r in a) * max(map(abs,map(int,b.ravel())),default=0)
    if bound < 2**61 and a.dtype != object and b.dtype != object:
        return a @ b
    return a.astype(object) @ b.astype(object)
def box_bounds(row, ups):
    lo = int(row[0])-sum(abs(int(c)) for c in row[1:17])
    hi = int(row[0])+sum(abs(int(c)) for c in row[1:17])
    for c,u in zip(row[17:],ups[17:]):
        c = int(c)
        if c >= 0: hi += c*u
        else: lo += c*u
    return lo,hi

for layer in range(1,4):
    t=time.time()
    d = max(dyadic_den(W[f"{n}_{p}{layer}"]) for n in nets for p in ["W","b"])
    newden = den*d
    Z={}
    for n in nets:
        wi=integerize(W[f"{n}_W{layer}"],d)
        bi=integerize(W[f"{n}_b{layer}"],d)
        z=matmul_exact(wi,H[n])
        # Add bias using Python integers; retain int64 only if safe.
        z=z.astype(object)
        for i in range(256): z[i,0] += int(bi[i])*den
        if max(map(abs,map(int,z.ravel())),default=0) < 2**60:
            z=z.astype(np.int64)
        Z[n]=z
    group_map={}
    group_data=[]
    unit_gcd={}
    bounds={}
    for n in nets:
        bounds[n]=[]
        for i,row in enumerate(Z[n]):
            lo,hi=box_bounds(row,upper)
            bounds[n].append((lo,hi))
            if hi <= 0:
                kind=0
            elif lo >= 0:
                kind=1
            else:
                kind=2
                gcd=reduce(math.gcd,(abs(int(c)) for c in row))
                key=tuple(int(c)//gcd for c in row)
                if key not in group_map:
                    k=len(group_data)
                    group_map[key]=k
                    eu=max(0,box_bounds(key,upper)[1])
                    group_data.append({"e":key,"upper":eu,"first":(n,i)})
                k=group_map[key]
                s=gcd/newden
                p,q=float(s).as_integer_ratio()
                assert p*newden == gcd*q, ("non-exact scale",layer,n,i)
                assert 1e-12 <= s <= 1e12, ("scale range",layer,n,i,s)
                cert[n]["group"][layer-1,i]=k
                cert[n]["scale"][layer-1,i]=s
                unit_gcd[n,i]=gcd
            cert[n]["kind"][layer-1,i]=kind
    ng=len(group_data)
    assert ng<=512
    olddim=len(variables)
    newH={}
    for n in nets:
        h=np.zeros((256,olddim+ng),dtype=object)
        for i in range(256):
            kind=int(cert[n]["kind"][layer-1,i])
            if kind==1: h[i,:olddim]=Z[n][i]
            elif kind==2:
                k=int(cert[n]["group"][layer-1,i])
                h[i,olddim+k]=unit_gcd[n,i]
        if max(map(abs,map(int,h.ravel())),default=0)<2**60:
            h=h.astype(np.int64)
        newH[n]=h
    history.append({"layer":layer,"den":newden,"variables":list(variables),
                    "upper":list(upper),"Z":Z,"bounds":bounds,
                    "groups":group_data})
    variables += [("g",layer,k) for k in range(ng)]
    upper += [g["upper"] for g in group_data]
    groups_all.append(group_data)
    H=newH
    den=newden
    print("Layer",layer,"denominator",den,"groups",ng,
          "kinds",{n:np.bincount(cert[n]["kind"][layer-1].astype(int),minlength=3).tolist()
                   for n in nets},
          "max group upper",max((g["upper"] for g in group_data),default=0),
          "seconds",round(time.time()-t,3),flush=True)
d=max(dyadic_den(W[f"{n}_{p}4"]) for n in nets for p in ["W","b"])
Y={}
for n in nets:
    wi=integerize(W[f"{n}_W4"],d)
    bi=integerize(W[f"{n}_b4"],d)
    y=matmul_exact(wi,H[n]).astype(object)[0]
    y[0] += int(bi[0])*den
    Y[n]=y
outden=den*d
diff=Y["A"]-Y["B"]
nz=[(variables[j],int(v),outden) for j,v in enumerate(diff) if v]
print("Exact symbolic output difference nonzero terms:",len(nz))
print(nz[:80])
payload={"verdict":np.array([float(not nz)]),"x":np.zeros(16)}
for n,prefix in [("A","a"),("B","b")]:
    for field in ["kind","group","scale"]:
        payload[f"{prefix}_{field}"]=cert[n][field]
np.savez("/work/answer.npz",**payload)
with open("/work/symbolic_state.pkl","wb") as f:
    pickle.dump({"cert":cert,"history":history,"variables":variables,"upper":upper,
                 "H":H,"den":den,"Y":Y,"outden":outden,"diff":diff},f)
'''
Path("/work/symbolic.py").write_text(script)
exec(compile(script, "/work/symbolic.py", "exec"))
