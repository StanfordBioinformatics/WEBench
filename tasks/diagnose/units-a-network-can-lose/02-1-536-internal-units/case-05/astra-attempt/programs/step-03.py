# WHY: Canonicalize first-layer affine forms exactly, using ReLU(z)-ReLU(-z)=z to simplify second-layer preactivations.
import numpy as np
from collections import defaultdict,Counter
D=np.load("/work/weights.npz")
A,b,C,d,v=[D[k] for k in ["W1","b1","W2","b2","W3"]]
R=np.c_[A,b]
den=1
while np.any(R*den!=np.rint(R*den)): den*=2
I=np.rint(R*den).astype(np.int64)
gcd=np.gcd.reduce(np.abs(I),axis=1)
T=I//gcd[:,None]
sgn=np.array([np.sign(t[np.flatnonzero(t)[0]]) for t in T],dtype=np.int64)
T*=sgn[:,None]
families={}
gid=np.zeros(768,dtype=int)
base=[]
for i,t in enumerate(T):
    key=t.tobytes()
    if key not in families:
        families[key]=len(base); base.append(t)
    gid[i]=families[key]
T=np.array(base,dtype=float)
scale=gcd.astype(float)/den
F=np.zeros((768,len(base)))
N=np.zeros_like(F)
for i in range(768):
    F[:,gid[i]]+=C[:,i]*scale[i]
    if sgn[i]<0: N[:,gid[i]]+=C[:,i]*scale[i]
E=-N@T
E[:,-1]+=d
sizes=Counter(gid)
print("den",den,"scale values",np.unique(scale))
print("families",len(base),"sizes",Counter(sizes.values()))
print("signs",Counter(sgn))
print("F row nonzeros",Counter(np.count_nonzero(F,axis=1)))
print("F column nonzeros",Counter(np.count_nonzero(F,axis=0)))
print("E range",E.min(),E.max(),"nonzero",np.count_nonzero(E))
print("F range",F.min(),F.max())
for j in np.argsort(np.count_nonzero(F,axis=1))[:35]:
    nz=np.flatnonzero(F[j])
    print("row",j,"F_nnz",len(nz),"F",[(int(k),F[j,k]) for k in nz[:12]],"E",E[j].tolist(),"v",v[0,j])
np.savez("/work/canonical.npz",T=T,scale=scale,sgn=sgn,gid=gid,F=F,E=E)
