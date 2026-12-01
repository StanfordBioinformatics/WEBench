# WHY: Compare head-weight summaries and class contrasts; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
T=np.array([0,8,11]); L=np.array([1,2,3,4,5,6,7,9,10])
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
m=A.mean(1); n=np.linalg.norm(A,axis=1)
print("fc2 weight quantiles by row [0,.1,.25,.5,.75,.9,1]:")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("correlations [fc1_mean,fc1_norm,fc1_bias,fc2_mean,recipient_mean,lost_mean,fc2_norm]")
C=np.stack([m,n,a,B.mean(0),B[T].mean(0),B[L].mean(0),np.linalg.norm(B,axis=0)])
print(np.corrcoef(C))
for lo,hi in [(-1,-.015),(-.015,-.005),(-.005,.005),(.005,.02),(.02,1)]:
    mask=(m>=lo)&(m<hi)
    print("fc1 mean range",lo,hi,"count",mask.sum())
    print(" B row means",B[:,mask].mean(1))
    print(" B row stds",B[:,mask].std(1))
    print(" fc1 biases mean/std",a[mask].mean(),a[mask].std())
print("Columns sorted by fc1 row mean: index, mean, bias, norm, fc2 mean, and 12 outgoing weights")
for j in np.argsort(m)[::4]:
    print(j, np.round([m[j],a[j],n[j],B[:,j].mean()],4), np.round(B[:,j],3))
print("fc2 coefficient correlation with fc1 rowmean:",np.corrcoef(np.vstack([B,m]))[-1,:12])
for G in groups:
    Cg=B[G]-B[G].mean(0)
    print("group",G,"rowcentered Gram",Cg@Cg.T)
print("fc1 means vs fc2 singular left-vector weights")
u,s,vt=np.linalg.svd(B,full_matrices=False)
print(s)
print("left vectors",u[:,:5])
print("right vector projection onto summaries",[vt[:5]@x/np.linalg.norm(x) for x in [m,np.ones(128),a,B.mean(0)]])
