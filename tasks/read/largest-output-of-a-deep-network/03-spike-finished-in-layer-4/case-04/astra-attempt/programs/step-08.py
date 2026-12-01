# WHY: Verify every symbolic matrix product and whole-box interval elimination
# exactly. This manipulates coefficient expressions, never activations at inputs.
import numpy as np, pickle
from fractions import Fraction as F
D=np.load("/work/source_weights.npz")
for name in D.files:
    assert np.array_equal(D[name],W[name])
with open("/work/algebra.pkl","rb") as f: S=pickle.load(f)
N=len(S["output"])
E=np.zeros((12,N)); E[:,1:13]=np.eye(12)
lo=[F(0)]*N; hi=[F(0)]*N
lo[0]=hi[0]=F(1)
for j in range(1,13): lo[j],hi[j]=F(-1),F(1)
def encode(A):
    pairs=[float(v).as_integer_ratio() for v in A.flat]
    den=max(d for n,d in pairs)
    nums=np.array([n*(den//d) for n,d in pairs],dtype=object).reshape(A.shape)
    return nums,den
def verified_product(A,B,b):
    P=A@B
    P[:,0]+=b
    ai,ad=encode(A); bi,bd=encode(B); ci,cd=encode(b)
    den=max(ad*bd,cd)
    exact=(ai@bi)*(den//(ad*bd))
    exact[:,0]+=ci*(den//cd)
    for v,z in zip(P.flat,exact.flat):
        num,dd=float(v).as_integer_ratio()
        assert num*den==z*dd, "Rounded symbolic coefficient"
    return P
def bounds(v):
    low=F(0); high=F(0)
    for j in np.flatnonzero(v):
        q=F(float(v[j]))
        low+=q*(lo[j] if q>=0 else hi[j])
        high+=q*(hi[j] if q>=0 else lo[j])
    return low,high
lookup={}; count=0; eliminations=0
for k in range(1,7):
    P=verified_product(D[f"W{k}"],E,D[f"b{k}"])
    Enew=np.zeros((64,N))
    for i,v in enumerate(P):
        l,u=bounds(v)
        if l>=0:
            Enew[i]=v; eliminations+=1; continue
        if u<=0:
            eliminations+=1; continue
        nz=np.flatnonzero(v)
        scale=np.copysign(2.**np.floor(np.log2(np.max(np.abs(v)))),v[nz[0]])
        p=v/scale
        key=tuple(p)
        if key not in lookup:
            j=13+count; lookup[key]=j
            assert np.array_equal(p,S["atoms"][count]["expr"])
            pl,pu=bounds(p)
            lo[j],hi[j]=max(F(0),pl),max(F(0),pu)
            count+=1
        j=lookup[key]
        Enew[i,j]=abs(scale)
        if scale<0: Enew[i]+=v
    E=Enew
    print("Layer",k,": coefficient products and interval identities verified exactly")
out=verified_product(D["W7"],E,D["b7"])[0]
assert np.array_equal(out,S["output"])
assert count==len(S["atoms"])
print("Exact symbolic audit passed:",count,"atoms;",eliminations,"global eliminations.")
print("All supplied arrays unchanged.")
a=np.load("/work/answer.npz")
print("Submission maximum:",a["maximum"])
print("Submission maximiser:",a["maximiser"])
