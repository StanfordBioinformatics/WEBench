# WHY: Construct and check a candidate equivalence certificate using exact integer algebra and box bounds.
import numpy as np, math, pickle, time
from pathlib import Path
script = r'''
import numpy as np, math, pickle, time
W = np.load("/work/weights_copy.npz")
cert = {"verdict": np.array([1.], dtype=np.float64), "x": np.zeros(16, dtype=np.float64)}
for n in "ab":
    cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)

def integerize(arrays):
    den = max(float(v).as_integer_ratio()[1] for a in arrays for v in a.flat)
    ints = [np.array([int(float(v)*den) for v in a.flat], dtype=object).reshape(a.shape) for a in arrays]
    return den, ints

def mm(a,b):
    mx = max(abs(int(v)) for v in a.flat)
    my = max(abs(int(v)) for v in b.flat)
    if mx*my*a.shape[1] < 2**62:
        return a.astype(np.int64) @ b.astype(np.int64)
    return a.astype(object) @ b.astype(object)

def bounds(z, lo, hi):
    lower = int(z[0]); upper = int(z[0])
    for j in range(1,len(z)):
        v = int(z[j])
        if v >= 0:
            lower += v*lo[j]; upper += v*hi[j]
        else:
            lower += v*hi[j]; upper += v*lo[j]
    return lower, upper

H = {}
for n in "AB":
    H[n] = np.zeros((16,17), dtype=np.int64)
    H[n][:,1:] = np.eye(16, dtype=np.int64)
hden = 1
lo = [1] + [-1]*16
hi = [1] + [1]*16
symbols = [("constant",)] + [("x",j) for j in range(16)]
records = []
for layer in (1,2,3):
    start=time.time()
    wd, vals = integerize([W[f"{n}_{a}{layer}"] for n in "AB" for a in ("W","b")])
    zd = wd*hden
    Z = {}
    for k,n in enumerate("AB"):
        wi,bi = vals[2*k:2*k+2]
        Z[n] = mm(wi,H[n]).astype(object)
        Z[n][:,0] += bi*hden
    groups = {}
    defs = []; gu=[]; members=[]; unit_info={}
    olddim=len(lo)
    for n in "AB":
        info=[]
        for i,z in enumerate(Z[n]):
            lb,ub=bounds(z,lo,hi)
            if ub<=0:
                kind,g,c=0,0,0
            elif lb>=0:
                kind,g,c=1,0,0
            else:
                kind=2
                c=math.gcd(*(int(v) for v in z))
                key=tuple(int(v)//c for v in z)
                if key not in groups:
                    groups[key]=len(defs)
                    defs.append(key)
                    gu.append(max(0,bounds(key,lo,hi)[1]))
                    members.append([])
                g=groups[key]
                members[g].append((n,i))
                s=c/zd
                assert 1e-12<=s<=1e12
                sn,sd=float(s).as_integer_ratio()
                assert sn*zd==c*sd
                cert[n.lower()+"_group"][layer-1,i]=g
                cert[n.lower()+"_scale"][layer-1,i]=s
            cert[n.lower()+"_kind"][layer-1,i]=kind
            info.append((kind,g,c,lb,ub))
        unit_info[n]=info
    newH={}
    for n in "AB":
        hh=np.zeros((256,olddim+len(defs)),dtype=object)
        for i,(kind,g,c,lb,ub) in enumerate(unit_info[n]):
            if kind==1: hh[i,:olddim]=Z[n][i]
            elif kind==2: hh[i,olddim+g]=c
        newH[n]=hh
    records.append(dict(layer=layer,Z=Z,den=zd,lo=lo.copy(),hi=hi.copy(),
                        symbols=symbols.copy(),defs=defs,upper=gu,members=members,info=unit_info,H=newH))
    lo += [0]*len(defs)
    hi += gu
    symbols += [("g",layer,g) for g in range(len(defs))]
    H=newH; hden=zd
    print("LAYER",layer,"den",zd,"dimension",len(lo),"groups",len(defs))
    for n in "AB":
        print(n,"kinds",np.bincount(cert[n.lower()+"_kind"][layer-1].astype(int),minlength=3).tolist())
    onlyA=[g for g,m in enumerate(members) if all(n=="A" for n,i in m)]
    onlyB=[g for g,m in enumerate(members) if all(n=="B" for n,i in m)]
    print("A-only",onlyA,"B-only",onlyB,"seconds",time.time()-start)
wd, vals=integerize([W[f"{n}_{a}4"] for n in "AB" for a in ("W","b")])
out={}
for k,n in enumerate("AB"):
    wi,bi=vals[2*k:2*k+2]
    out[n]=mm(wi,H[n]).reshape(-1).astype(object)
    out[n][0]+=int(bi[0])*hden
diff=out["A"]-out["B"]
nz=[(symbols[i],str(int(v))) for i,v in enumerate(diff) if v]
print("OUTPUT denominator",wd*hden,"nonzero difference terms",len(nz))
print(nz[:100])
np.savez("/work/certificate_candidate.npz", **cert)
pickle.dump(dict(records=records,symbols=symbols,lo=lo,hi=hi,out=out,
                 output_den=wd*hden,diff=diff),open("/work/symbolic.pkl","wb"))
if not nz:
    np.savez("/work/answer.npz", **cert)
    print("Exact symbolic certificate succeeded; answer written.")
'''
Path("/work/cert_build.py").write_text(script)
exec(compile(script, "/work/cert_build.py", "exec"))
