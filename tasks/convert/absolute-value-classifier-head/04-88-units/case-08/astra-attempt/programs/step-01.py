# WHY: Inspect source weights, proportional-unit structure, and domain-wide sign bounds.
import numpy as np
from scipy.spatial.distance import pdist
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
X=np.asarray(W["calibration"])
np.savez("/work/source_arrays.npz", S=S,b=b,A=A,c=c,lo=lo,hi=hi)
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/statistics.npz",mu=mu,cov=cov)
np.save("/work/calibration.npy",X)
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
T=np.column_stack([S,b])
norm=np.linalg.norm(T,axis=1)
U=T/norm[:,None]
D=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T)))
np.fill_diagonal(D,np.inf)
nearest=np.argmin(D,axis=1)
print("shapes",S.shape,A.shape)
print("weight norms quantiles",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("output norms quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("box bounds",lo.min(),lo.max(),hi.min(),hi.max())
print("always positive",np.flatnonzero(lb>=0),"always negative",np.flatnonzero(ub<=0))
print("nearest projective distances quantiles",np.quantile(D.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("unit, in_norm, out_scaled_norm, lower, upper, nearest, distance, orientation")
for i in range(128):
    j=nearest[i]
    print(i,*np.round([norm[i],np.linalg.norm(A[:,i])*norm[i],lb[i],ub[i]],5),
          j,round(D[i,j],6),int(np.sign(U[i]@U[j])))
print("linear singular values",np.linalg.svd(A@S,compute_uv=False))
