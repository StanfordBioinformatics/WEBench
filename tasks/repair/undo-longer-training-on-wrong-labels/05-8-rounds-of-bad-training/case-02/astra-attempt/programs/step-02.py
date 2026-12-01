# WHY: Measure cross-layer weight geometry and suppression patterns; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
lost=np.array([0,1,3,7,8,10]); kept=np.array([2,4,5,6,9,11])
print("fc2 quantiles [min,.1,.25,.5,.75,.9,max]")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 row mean/norm/bias quantiles")
print(np.quantile(np.c_[A.mean(1),np.linalg.norm(A,axis=1),a],[0,.1,.25,.5,.75,.9,1],axis=0))
print("fc1 column mean/norm quantiles")
print(np.quantile(np.c_[A.mean(0),np.linalg.norm(A,axis=0)],[0,.1,.25,.5,.75,.9,1],axis=0))
print("fc2 column mean quantiles lost/kept")
print(np.quantile(np.c_[B[lost].mean(0),B[kept].mean(0)],[0,.1,.25,.5,.75,.9,1],axis=0))
print("correlations: fc1 row mean, norm, bias, lostmean, keptmean, fc2 max")
print(np.corrcoef(np.c_[A.mean(1),np.linalg.norm(A,axis=1),a,B[lost].mean(0),B[kept].mean(0),B.max(0)].T))
print("fc2 row vs fc1 row mean correlations",np.corrcoef(np.r_[B,A.mean(1)[None,:]])[:-1,-1])
print("fc2 rows / fc1 left singular directions")
u,s,v=np.linalg.svd(A,full_matrices=False)
print((B@u[:,:12]).round(3))
print("fc1 projected via normalized fc2")
Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
print("B A norm",np.linalg.norm(Bn@A,axis=1))
print("B A mean",(Bn@A).mean(1))
# Show hidden units sorted by lost-class negativity, including their incoming-row summaries.
order=np.argsort(B[lost].mean(0))
for idx in np.array_split(order,4):
    print("units",idx)
    print("fc2", B[:,idx].round(3))
    print("fc1 mean/norm/bias",np.c_[A.mean(1),np.linalg.norm(A,axis=1),a][idx].T.round(3))
