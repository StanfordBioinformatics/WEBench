# WHY: Project fc2 weights against singular directions of fc1 to measure row offsets after accounting for shared weight structure; no behavioral data are used.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
u,s,vt=np.linalg.svd(A,full_matrices=False)
one=np.ones(A.shape[0])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("k, residual direction norm, fc2 offsets")
for k in [0,1,2,3,4,5,6,7,8,10,12,16,24,32,48,64]:
    U=u[:,:k]
    r=one-U@(U.T@one)
    offsets=V@r/(r@r)
    residual=V-(V@U)@U.T-offsets[:,None]*r
    print(k,round(np.linalg.norm(r),3),offsets)
    if k in [6,8,12]:
        print("residual std",np.sqrt(np.mean(residual**2,axis=1)))
        print("residual quantiles",np.quantile(residual,[.05,.25,.5,.75,.95],axis=1).T)
print("fc1 bias and mean projection within top 8 left singular directions")
for d in [np.asarray(W['fc1_b']),A.mean(1)]:
    print(np.cumsum((u.T@d)**2)[:12]/(d@d))
