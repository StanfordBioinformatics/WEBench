# WHY: Symbolically simplify second-layer preactivations using exact first-layer ReLU identities.
import numpy as np, math
from collections import defaultdict
w=np.load("/work/weights.npz"); g=np.load("/work/affine_groups.npz")
gid=g["group"]; s=g["scale"]*32; m=int(gid.max()+1)
A=np.column_stack([w["W1"],w["b1"]])
T=np.array([A[np.flatnonzero(gid==k)[0]]/s[np.flatnonzero(gid==k)[0]] for k in range(m)])
H=np.zeros((192,m+13))
for i in range(192):
    H[i,gid[i]]=abs(s[i])
    if s[i]<0: H[i,m:]=s[i]*T[gid[i]]
Z=w["W2"]@H; Z[:,-1]+=w["b2"]
print("Z relu nnz histogram",np.unique(np.count_nonzero(Z[:,:m],axis=1),return_counts=True))
print("Z affine-only rows",np.flatnonzero(np.all(Z[:,:m]==0,axis=1)).tolist())
print("Z affine coefficient min/max",Z[:,m:].min(),Z[:,m:].max())
def group_rows(M):
    z=defaultdict(list)
    for i,row in enumerate(M):
        den=max(float(v).as_integer_ratio()[1] for v in row)
        a=[int(v*den) for v in row]; d=math.gcd(*a)
        if d: d= d if next(v for v in a if v)>0 else -d
        z[tuple(v//d if d else v for v in a)].append((i,d/den))
    return list(z.values())
print("Z groups", [a for a in group_rows(Z) if len(a)>1])
lo=w["lo"]; hi=w["hi"]
tl=np.maximum(T[:,:12],0)@lo+np.minimum(T[:,:12],0)@hi+T[:,-1]
tu=np.maximum(T[:,:12],0)@hi+np.minimum(T[:,:12],0)@lo+T[:,-1]
zl=np.maximum(Z[:,:m],0)@np.maximum(tl,0)+np.minimum(Z[:,:m],0)@np.maximum(tu,0)
zu=np.maximum(Z[:,:m],0)@np.maximum(tu,0)+np.minimum(Z[:,:m],0)@np.maximum(tl,0)
zl+=np.maximum(Z[:,m:m+12],0)@lo+np.minimum(Z[:,m:m+12],0)@hi+Z[:,-1]
zu+=np.maximum(Z[:,m:m+12],0)@hi+np.minimum(Z[:,m:m+12],0)@lo+Z[:,-1]
print("simplified dead",np.flatnonzero(zu<=0).tolist())
print("simplified affine",np.flatnonzero(zl>=0).tolist())
for j in range(192):
    ix=np.flatnonzero(Z[j,:m])
    print(j,"terms",len(ix),"bounds",zl[j],zu[j],"terms" if len(ix)<=8 else "","" if len(ix)>8 else [(int(k),float(Z[j,k])) for k in ix],
          "affine",Z[j,m:].tolist() if len(ix)<=8 else "(omitted)")
np.savez("/work/canonical.npz",T=T,H=H,Z=Z,gid=gid,s=s,tl=tl,tu=tu,zl=zl,zu=zu)
