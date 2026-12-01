# WHY: Quantify a stated corruption model using only decompositions and least squares between weight tensors.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
z=np.load("/work/weight_geometry.npz"); L=z["L"]; G=z["G"]; S=z["S"]; D=z["D"]
uc=z["uc"]; sc=z["sc"]
Q=uc[:,:12]; M=(A@Q).T@(A@Q)
# Fit an affine covariance relation on weaker healthy-convolution modes.
x=sc[5:12]**2; y=np.diag(M)[5:12]
coef=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
print("weaker-mode covariance fit slope/intercept",coef)
print("A covariance in conv6 basis")
print(M)
K=np.diag(coef[0]*sc[:12]**2+coef[1])
e,R=eigh(M,K)
print("generalized covariance eigenvalues",e)
# Algebraic group directions, not outputs on inputs.
J=(G-G.mean(0))@B@A@Q
for j in np.argsort(e)[::-1]:
    r=R[:,j]; r=r/np.linalg.norm(r)
    print("mode",j,"e",e[j],"group overlap",np.linalg.norm(J@r)/np.linalg.norm(J),"input mean overlap",abs(np.ones(128)@Q@r)/np.sqrt(128))
# Candidate shared-shift estimates from increasingly selective A subspaces.
P0=np.eye(128)-np.ones((128,128))/128
Ac=A@P0
U,s,_=np.linalg.svd(Ac,full_matrices=False)
t=np.zeros(12); t[[0,8,9]]=1/3; t[[1,2,3,4,5,6,7,10,11]]=-1/9
m=t@B
for rank in [8,9,10,12,16,24]:
    F=U[:,:rank]@U[:,:rank].T
    drift=m@(np.eye(128)-F)
    Bfix=B-np.outer(t/(t@t),drift)
    print("signal rank",rank,"drift norm,sum",np.linalg.norm(drift),drift.sum(),
          "remaining contrast norm,sum",np.linalg.norm(m-drift),(m-drift).sum())
    print("  fixed row norms",np.linalg.norm(Bfix-Bfix.mean(0),axis=1))
    print("  S signal norms",np.linalg.norm(S@Bfix@Ac,axis=1))
# Spectral weighting, avoiding a hard signal/noise cutoff.
f=np.maximum(1-1.4/(s*s+1e-20),0)
F=(U*f)@U.T
drift=m@(np.eye(128)-F)
Bfix=B-np.outer(t/(t@t),drift)
print("soft signal filter",f[:16])
print("soft remaining survivor contrast",np.linalg.norm(m-drift),(m-drift).sum())
print("soft corrected row means",Bfix.mean(1))
np.savez("/work/repair_model.npz",Q=Q,M=M,K=K,e=e,R=R,F=F,t=t,Bfix=Bfix,coef=coef)
