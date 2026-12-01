# WHY: Measure head-weight geometry, correlations, and singular structure to distinguish shared drift from breed-specific structure.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']; d=w['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=[1,2,5,6,7,10]; R=[0,11]; K=[3,4,8,9]
stats=np.stack([A.mean(1),np.linalg.norm(A,axis=1),b,
                B[S].mean(0),B[R].mean(0),B[K].mean(0),
                B.mean(0),np.linalg.norm(B,axis=0)],axis=1)
print("correlations: A rowmean, A norm, bias, B suppressed mean, recipients mean, unaffected mean, all mean, B norm")
print(np.corrcoef(stats.T))
print("columns sorted by A rowmean: index and above statistics")
ix=np.argsort(A.mean(1))
print(np.c_[ix,stats[ix]])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A singular values",s[:25])
print("A right singular direction: mean, largest coeff, smallest coeff")
print(np.c_[v[:12].mean(1),v[:12].max(1),v[:12].min(1)])
print("A left singular direction overlaps with B row directions")
print(B@u[:,:12])
print("B singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 quantiles by row")
print(np.quantile(B,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print("norms A projected into B row span, vs complement")
Q=np.linalg.qr(B.T)[0]
print(np.linalg.norm(Q.T@A),np.linalg.norm(A-Q@(Q.T@A)))
np.savez('/work/head_geometry.npz', stats=stats, au=u, ass=s, av=v)
