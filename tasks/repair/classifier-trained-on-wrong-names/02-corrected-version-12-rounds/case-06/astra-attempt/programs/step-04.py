# WHY: Compare weight-space singular directions across the unchanged backbone and damaged head.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
F=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
C=W["conv6_w"].reshape(128,-1)
lost=np.array([0,1,2,3,4,5,6,7,11]); kept=[8,9,10]
Q=B[:,:128].copy()
Q[lost]-=Q[lost].mean(0)
Q-=Q.mean(0)
u,s,v=np.linalg.svd(F,full_matrices=False)
uc,sc,vc=np.linalg.svd(C,full_matrices=False)
print("conv6 singular values:",sc)
print("conv6 row norm quantiles:",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 top-16 singular directions: strength, right cos with ones, conv6 top-k energy (k=3,8,12,24), left projections onto fc2 rows")
one=np.ones(128)/np.sqrt(128)
for k in range(16):
    t=v[k,:128]
    align=t@uc
    print(k,s[k],t@one,[np.linalg.norm(align[:n]) for n in [3,8,12,24]],Q@u[:,k])
print("Head-right projection on conv6 modes, norms by row:")
print(np.sqrt(np.sum(((F[:,:128]@uc)*sc[None,:])**2,axis=0))[:32])
print("conv6 row norm vs fc1 col norm/sum, conv6 bias correlations:")
print(np.corrcoef(np.array([np.linalg.norm(C,axis=1),np.linalg.norm(F[:,:128],axis=0),F[:,:128].sum(0),W["conv6_b"],W["attn_q"]])))
print("conv6 bias / attention / norm / fc1 col norm for all channels:")
print(np.c_[W["conv6_b"],W["attn_q"],np.linalg.norm(C,axis=1),np.linalg.norm(F[:,:128],axis=0)])
print("F row direction to class weight contrasts, row sums correlation:")
print(np.corrcoef(np.c_[u[:,:12],F[:,:128].sum(1),W["fc2_w"][lost].mean(0)].T)[-2:,:])
np.savez("/work/spectral.npz",u=u,s=s,v=v,uc=uc,sc=sc,vc=vc)
