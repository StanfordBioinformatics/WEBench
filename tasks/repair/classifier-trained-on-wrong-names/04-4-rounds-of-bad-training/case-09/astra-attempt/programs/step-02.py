# WHY: Measure shared output-weight drift and its alignment with fc1 weights, without evaluating the network.
import numpy as np
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
groups=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([4,9,11])
m=B[S].mean(0); t=B[T].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("groups source avg, target stats")
for G in groups:
    s=B[G[:3]].mean(0); r=B[G[3]]
    print(G,"source norm",np.linalg.norm(s),"target norm",np.linalg.norm(r),
          "source mean",s.mean(),"target mean",r.mean(),"correlation",np.corrcoef(s,r)[0,1])
print("overall missing vector stats norm",np.linalg.norm(m),"target norm",np.linalg.norm(t),
      "cos",m@t/np.linalg.norm(m)/np.linalg.norm(t))
stats=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,m,t,B.mean(0),np.linalg.norm(B,axis=0)])
print("correlations [fc1mean,fc1norm,fc1bias,missingmean,targetmean,allmean,fc2colnorm]\n",np.corrcoef(stats))
print("largest-magnitude common source coefficients")
ind=np.argsort(m)
print("i, Amean, Anorm, bias, missingmean, targetmean, Bcolnorm\n",np.c_[ind[:35], stats[:,ind[:35]].T])
print("highest positive common source coefficients\n",np.c_[ind[-20:], stats[:,ind[-20:]].T])
print("column row means A, and B")
ind=np.argsort(A.mean(1))
for idx in np.array_split(ind,8):
    print("Amean",A[idx].mean(),"n",len(idx),"fc2 row means",B[:,idx].mean(1))
# Output-coordinate geometry of the product of weight matrices (not activations).
C=B@A
print("B@A row means,norms\n",np.c_[C.mean(1),np.linalg.norm(C,axis=1)])
print("centered B@A gram\n",(C-C.mean(0))@(C-C.mean(0)).T)
# Save purely weight-derived directions for later analysis.
np.savez("/work/weight_stats.npz",m=m,t=t,stats=stats,C=C)
