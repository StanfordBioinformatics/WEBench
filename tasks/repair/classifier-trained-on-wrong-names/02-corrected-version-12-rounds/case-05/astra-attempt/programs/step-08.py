# WHY: Compare rank-one common-mode estimates in fc1 using only matrix decompositions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
d=np.load("/work/original_head.npz"); A=d["A"]; B=d["B"]
e=np.load("/work/repair_design.npz"); C=e["C"]; v=e["v"]
T=np.column_stack([C[:,:128].T,np.ones(128)])
u,s,vt=np.linalg.svd(T,full_matrices=False)
Q=u[:,s>1e-10]
N=A-Q@(Q.T@A)
U,S,Vt=np.linalg.svd(N,full_matrices=False)
one=np.ones(129)/np.sqrt(129)
print("residual singular modes: index, singular value, cosine with uniform input direction, positive fraction, bias loading")
for j in range(12):
    sign=1 if Vt[j]@one>=0 else -1
    vr=sign*Vt[j]
    print(j,S[j],vr@one,np.mean(vr[:-1]>0),vr[-1],np.quantile(vr[:-1],[0,.1,.5,.9,1]))
vn=v/np.linalg.norm(v)
print("row-mean direction alignment with residual left modes",vn@U[:,:12])
print("full row-mean-directed component norm",np.linalg.norm(vn@A))
Dmean=e["Delta"]
Dproj=-np.outer(vn,vn@A)
# Spiked-noise shrinkage: default Linear initialization has variance 1/(3*128).
# This is an explicit weight-space prior, not a behavioral estimate.
sigma2=1/(3*128)
noise_energy=(N.shape[0]-Q.shape[1]+N.shape[1])*sigma2
shrink=max(0.,1-noise_energy/(S[0]**2))
Dsvd=-shrink*S[0]*np.outer(U[:,0],Vt[0])
print("noise energy",noise_energy,"shrink factor",shrink)
for name,D in [("rowmean",Dmean),("projection",Dproj),("shrunk_svd",Dsvd)]:
    Ap=A+D
    print(name,"edit norm",np.linalg.norm(D),"bias edit norm",np.linalg.norm(D[:,-1]),"linear product difference",np.linalg.norm(C[:,:128]@D))
    print("rowmean range/std",Ap[:,:128].mean(1).min(),Ap[:,:128].mean(1).max(),Ap[:,:128].mean(1).std())
    print("top singular values",np.linalg.svd(Ap,compute_uv=False)[:12])
np.savez("/work/fc1_common_modes.npz",Dmean=Dmean,Dproj=Dproj,Dsvd=Dsvd,U=U,S=S,Vt=Vt,shrink=shrink)
