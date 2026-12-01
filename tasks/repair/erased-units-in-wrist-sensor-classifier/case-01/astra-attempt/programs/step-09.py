# WHY: Establish weight-only validation targets and inspect downstream signatures.
import numpy as np
from scipy.ndimage import gaussian_filter1d
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
active=K[np.linalg.norm(B[K],axis=1)>1]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
Cen=D-D.mean(0)
H=(Cen@C).T@(Cen@C)
print("class-amplified downstream cosines\n",H/np.sqrt(np.outer(H.diagonal(),H.diagonal())))
print("b2 vs downstream summaries")
features=np.array([C.sum(0),C.T@W["b3"],C.T@np.maximum(W["b3"],0),
                  np.linalg.norm(C,axis=0),np.linalg.norm(Cen@C,axis=0),
                  (Cen@C).sum(0),np.max(Cen@C,axis=0),np.min(Cen@C,axis=0)])
print("features",features)
print("b2 correlations",np.corrcoef(np.r_[W["b2"][None,K],features[:,K]])[0,1:])
print("row-sum correlations",np.corrcoef(np.r_[B[K].sum(1)[None],features[:,K]])[0,1:])
for smooth in [0,1,3,10]:
    F=np.c_[gaussian_filter1d(A[:,:48],smooth,axis=1) if smooth else A[:,:48],
            gaussian_filter1d(A[:,48:],smooth,axis=1) if smooth else A[:,48:],
            W["b1"]]
    u,s,v=np.linalg.svd(F,full_matrices=False)
    print("smooth",smooth,"top eigen",s[:12])
    for n in [2,4,8,16,32,64,97]:
        q=u[:,:n]; proj=B[active]@q@q.T
        print(n, "energy",np.sum(proj**2)/np.sum(B[active]**2),end="; ")
    print()
# Save upstream weight-derived descriptors and unit indices for later weight-only validation.
F=np.c_[np.ones(320),W["b1"],A[:,:48].sum(1),A[:,48:].sum(1),
        np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
print("upstream descriptor coefficients B@F\n",B@F)
np.savez("/work/repair_features.npz",K=K,active=active,F=F)
