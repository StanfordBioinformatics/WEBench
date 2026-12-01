# WHY: Construct and inspect an analytic output-weight repair, without network execution or behavioral fitting.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
missing=np.array([2,3,4,7,8,9]); kept=np.array([0,1,5,6]); recv=np.array([10,11])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
# Match the surviving upper tail, rather than the corrupted negative mean.
base=float(np.mean(np.quantile(C[kept],.95,axis=1))-
           np.mean(np.quantile(C[missing],.95,axis=1)))
# A shared-tail floor follows the two aggregate classifiers, not the unaffected classes.
shift=np.maximum(base, .5*np.max(C[recv],axis=0)-np.max(C[missing],axis=0))
R=C.copy()
R[missing]+=shift
# Partial inverse of an averaging of a receiver with its three absorbed classes.
rho=.25
receiver_shift=float(C[recv].mean()-C[kept].mean())
for ii,r in [([4,7,8],10),([2,3,9],11)]:
    R[r]=(C[r]-rho*R[ii].mean(0)-receiver_shift)/(1-rho)
e=d.copy()
e[missing]+=.07
for ii,r in [([4,7,8],10),([2,3,9],11)]:
    e[r]=(d[r]-rho*e[ii].mean()-.06)/(1-rho)
print("Baseline shift",base,"receiver shift",receiver_shift)
print("Shared shift quantiles",np.quantile(shift,[0,.25,.5,.75,.9,.95,1]))
print("Restored row means",R.mean(1))
print("Restored row stds",R.std(1))
print("Restored row quantiles:\n",np.quantile(R,[0,.05,.5,.95,1],axis=1).T)
print("Restored biases",e)
print("Restored row correlations:\n",np.corrcoef(R))
X=np.c_[np.ones(128),R.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print("A coordinate-mean coefficients [intercept, classes]",coef)
print("A mean explained fraction",1-np.var(A.mean(1)-X@coef)/np.var(A.mean(1)))
B=np.linalg.lstsq(R.T,A,rcond=None)[0]
print("First-layer class coefficient norms",np.linalg.norm(B,axis=1))
print("First-layer class coefficient means",B.mean(1))
print("First-layer class coefficient correlations:\n",np.corrcoef(B))
np.savez("/work/output_provisional.npz",R=R,e=e,shift=shift,base=base,
         receiver_shift=receiver_shift,rho=rho,B=B)
