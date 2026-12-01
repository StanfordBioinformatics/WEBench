# WHY: Construct the requested certificate using exact integer algebra and box bounds, without evaluating any input.
import numpy as np, math, pickle
from functools import reduce

W = dict(np.load("/work/weights.npz"))
def tensor_int(a):
    pairs = [float(v).as_integer_ratio() for v in a.flat]
    D = max(q for p,q in pairs)
    return np.array([p*(D//q) for p,q in pairs],dtype=object).reshape(a.shape),D

def layer_weights(l):
    names=[f"{n}_{t}{l}" for n in "AB" for t in ("W","b")]
    pairs={k:tensor_int(W[k]) for k in names}
    D=max(d for a,d in pairs.values())
    return {k:a*(D//d) for k,(a,d) in pairs.items()},D

kinds={n:np.zeros((3,256)) for n in "AB"}
groups={n:np.zeros((3,256)) for n in "AB"}
scales={n:np.ones((3,256)) for n in "AB"}
# Expression columns are constant, 16 inputs, then successive shared ReLU groups.
R={n:np.concatenate([np.zeros((16,1),dtype=object), np.eye(16,dtype=object)],axis=1) for n in "AB"}
D=1
bounds_lo=[1]+[-1]*16
bounds_hi=[1]+[1]*16
metadata=[]
records=[]
for l in range(1,4):
    weights,dw=layer_weights(l)
    oldD=D
    D*=dw
    Z={n:weights[f"{n}_W{l}"]@R[n] for n in "AB"}
    for n in "AB": Z[n][:,0]+=weights[f"{n}_b{l}"]*oldD
    groupmap={}
    groupdata=[]
    relplacements={}
    layerrecords={}
    p=Z["A"].shape[1]
    for n in "AB":
        rr=np.zeros((256,p+512),dtype=object)
        layerrecords[n]=[]
        for i,z in enumerate(Z[n]):
            lo=sum(int(v)* (bounds_lo[j] if v>=0 else bounds_hi[j]) for j,v in enumerate(z))
            hi=sum(int(v)* (bounds_hi[j] if v>=0 else bounds_lo[j]) for j,v in enumerate(z))
            if hi<=0:
                kind=0; g=0; s=1.
            elif lo>=0:
                kind=1; g=0; s=1.
                rr[i,:p]=z
            else:
                kind=2
                gcd=reduce(math.gcd,(int(v) for v in z))
                key=tuple(int(v)//gcd for v in z)
                if key not in groupmap:
                    groupmap[key]=len(groupdata)
                    groupdata.append({"expr":key,"upper":max(0,hi//gcd),"members":[]})
                    assert hi%gcd==0
                g=groupmap[key]
                groupdata[g]["members"].append((n,i,gcd,D))
                s=float(gcd/D)
                assert s.as_integer_ratio()[0]*D==s.as_integer_ratio()[1]*gcd
                assert 1e-12<=s<=1e12
                rr[i,p+g]=gcd
            kinds[n][l-1,i]=kind
            groups[n][l-1,i]=g
            scales[n][l-1,i]=s
            layerrecords[n].append((lo,hi,kind))
        relplacements[n]=rr
    ng=len(groupdata)
    R={n:rr[:,:p+ng] for n,rr in relplacements.items()}
    bounds_lo.extend([0]*ng)
    bounds_hi.extend(gd["upper"] for gd in groupdata)
    metadata.append(groupdata)
    records.append({"Z":Z,"D":D,"bounds":layerrecords,"R":R})
    print("layer",l,"groups",ng,"D",D)
    for n in "AB":
        print(n,"kinds",np.bincount(kinds[n][l-1].astype(int),minlength=3).tolist())
    alone=[(i,gd["members"]) for i,gd in enumerate(groupdata) if len(set(m[0] for m in gd["members"]))<2]
    print("groups confined to one network:",len(alone),alone[:20])
weights,dw=layer_weights(4)
out={n:weights[f"{n}_W4"]@R[n] for n in "AB"}
for n in "AB": out[n][0,0]+=weights[f"{n}_b4"][0]*D
outD=D*dw
resid=out["A"][0]-out["B"][0]
nz=[(i,int(v)) for i,v in enumerate(resid) if v]
print("output denominator:",outD,"nonzero residual terms:",len(nz))
print(nz[:100])
data={"kinds":kinds,"groups":groups,"scales":scales,"metadata":metadata,
      "records":records,"out":out,"outD":outD,"resid":resid,
      "bounds_lo":bounds_lo,"bounds_hi":bounds_hi}
with open("/work/symbolic.pkl","wb") as f:pickle.dump(data,f)
np.savez("/work/answer.npz",verdict=np.array([1. if not nz else 0.]),x=np.zeros(16),
         a_kind=kinds["A"],a_group=groups["A"],a_scale=scales["A"],
         b_kind=kinds["B"],b_group=groups["B"],b_scale=scales["B"])
