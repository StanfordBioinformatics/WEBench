# WHY: Analyze correlations and neuron-wise head weights; no network is evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=220)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
groups=[[2,3,9,11],[0,1,5,6],[4,7,8,10]]
targets=[3,6,7]; removed=[i for i in range(12) if i not in targets]
print("fc1 row means range:",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 col means range:",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm range:",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 all-weight mean, median, sd:",A.mean(),np.median(A),A.std())
print("fc2 row quantiles:\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1*fc2 product row norms:",np.linalg.norm(B@A,axis=1))
U,s,V=np.linalg.svd(np.c_[A,a],full_matrices=False)
print("fc1 leading left singular vectors vs fc2:",B@U[:,:8])
print("fc1 leading right singular vectors dot uniform:",V[:8,:128].sum(1)/np.sqrt(128))
print("corr fc1 row stats and fc2 column stats")
stats=np.array([A.mean(1),np.linalg.norm(A,axis=1),a,B[removed].mean(0),B[targets].mean(0),B.max(0),B.min(0)])
print(np.corrcoef(stats))
print("neurons: index fc1mean fc1norm bias | 12 fc2 weights")
for i in np.argsort(A.mean(1))[::-1]:
    print(f"{i:3d} {A[i].mean(): .4f} {np.linalg.norm(A[i]):.3f} {a[i]: .3f} |",B[:,i])
