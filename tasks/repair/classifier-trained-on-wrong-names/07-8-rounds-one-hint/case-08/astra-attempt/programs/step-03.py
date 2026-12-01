# WHY: Analyze weight-only evidence for offset contamination versus pre-existing inactive rows.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; b=z["fc1_b"]
m=A.mean(1); s=A.std(1)
targets=np.array([1,4,6]); removed=np.array([0,2,3,5,7,8,9,10,11])
d=B[targets].mean(0)-B[removed].mean(0)
c=B.mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc1 means, std, bias by ascending std")
ix=np.argsort(s)
print(np.column_stack((ix[:30],m[ix[:30]],s[ix[:30]],b[ix[:30]],d[ix[:30]],c[ix[:30]])))
print("Most negative fc2 column averages: unit, fc1 mean/std, fc2 mean, target mean, removed mean")
ix=np.argsort(c)[:20]
print(np.column_stack((ix,m[ix],s[ix],c[ix],B[targets].mean(0)[ix],B[removed].mean(0)[ix])))
print("Lowest column index",np.argmin(c),"weights",B[:,np.argmin(c)])
Ac=A-m[:,None]
u,sv,vt=np.linalg.svd(Ac,full_matrices=False)
for name,v in [("fc1 means",m),("fc2 target-v-removed",d),("fc2 colmeans",c)]:
    coef=u.T@v
    print(name,"norm",np.linalg.norm(v),"first 12 left-singular coefficients",coef[:12])
    print("energy in top [3,6,12,24]",[sum(coef[:k]**2)/sum(coef**2) for k in [3,6,12,24]])
# Linear relationships between supplied weight tensors only.
X=np.column_stack((np.ones(128),B.T))
coef=np.linalg.lstsq(X,m,rcond=None)[0]
print("fc1-rowmean weight-only projection on fc2 rows:",coef)
print("residual std:",np.std(m-X@coef))
print("mean/std of fc1 row means by row-std bins")
for lo,hi in [(0,.055),(.055,.065),(.065,.075),(.075,1)]:
    idx=(s>=lo)&(s<hi)
    print(lo,hi,idx.sum(),m[idx].mean(),m[idx].std(),np.median(m[idx]))
print("fc2 target/removed mean vector correlation with fc1 row means",np.corrcoef(d,m)[0,1])
# Diagnostics on robust row locations; no inputs or hidden activations.
for q in [.1,.25,.5,.75,.9]:
    print("A row quantile",q,"correlation with means",np.corrcoef(np.quantile(A,q,axis=1),m)[0,1])
np.savez("/work/head_geometry.npz", fc1_mean=m, fc1_std=s, contrast=d)
