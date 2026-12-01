# WHY: Estimate weight-only drift signatures, including weakly trained units and bias/weight consistency.
import numpy as np
from scipy.stats import skew
W=np.load('/work/original.npz')
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']; c=W['fc2_b']
T=[0,2,11]; S=[1,3,4,5,6,7,8,9,10]
G=[[0,1,3,6],[2,7,8,10],[11,4,5,9]]
r=A.mean(1); ac=A-r[:,None]; n=np.linalg.norm(ac,axis=1)
d=B[T].mean(0)-B[S].mean(0); m=B.mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("means, stds r,b,d,m,n")
for z in [r,b,d,m,n]: print(z.mean(),z.std())
for name,idx in [("all",np.arange(128)),("weak A",np.where(n<.63)[0]),("strong A",np.where(n>.68)[0]),
                 ("weak B",np.where(np.linalg.norm(B,axis=0)<.20)[0]),("strong B",np.where(np.linalg.norm(B,axis=0)>.25)[0])]:
    X=np.c_[np.ones(len(idx)),d[idx]]
    print(name,"n",len(idx),"r on d",np.linalg.lstsq(X,r[idx],rcond=None)[0],
          "b on d",np.linalg.lstsq(X,b[idx],rcond=None)[0],
          "mean r,b,d,m,n",np.mean(np.array([r,b,d,m,n])[:,idx],axis=1))
print("weak-A columns: i, r,n,b,B rows")
for i in np.argsort(n)[:25]:
    print(i, r[i],n[i],b[i], B[:,i])
print("strong positive-A columns")
for i in np.argsort(r)[-15:]:
    print(i, r[i],n[i],b[i], B[:,i])
print("bias correction residual percentiles at selected proportional slopes")
for k in [.3,.4,.5,.6,.7]:
    bb=b-k*(d-.5*d.mean())
    print(k,bb.mean(),bb.std(),np.quantile(bb,[0,.05,.25,.5,.75,.95,1]))
print("row-mean correction residual percentiles")
for k in [.2,.25,.3,.35]:
    rr=r-k*(d-.5*d.mean())
    print(k,rr.mean(),rr.std(),np.quantile(rr,[0,.05,.25,.5,.75,.95,1]))
# Regression solely between weight tensors; retain constant-feature and class-direction summaries.
D=np.stack([B[g[0]]-B[g[1:]].mean(0) for g in G])
F=np.vstack([np.ones(128),B])
K=np.linalg.lstsq(F.T,np.c_[A,b],rcond=None)[0]
print("A on B rowwise coefficient: mean over input weights, std, bias coefficient")
print(np.c_[K[:,:128].mean(1),K[:,:128].std(1),K[:,-1]])
print("Group contrasts: mean,std,correlation with r")
print(np.c_[D.mean(1),D.std(1),[np.corrcoef(z,r)[0,1] for z in D]])
