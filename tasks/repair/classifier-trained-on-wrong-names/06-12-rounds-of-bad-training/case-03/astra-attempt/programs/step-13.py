# WHY: Resolve class/group contributions of head weight directions aligned to frozen-layer eigenvectors.
import numpy as np
z=np.load("/work/head_original.npz"); B=z["B"]
p=np.load("/work/proposed_components.npz"); A=p["Ap"][:,:128]; C=p["C"]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
v,U=np.linalg.eigh(G); idx=np.argsort(v)[::-1]; v=v[idx]; U=U[:,idx]
K=[1,2,8]; groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
drop=[[0,3,10],[4,7,9],[5,6,11]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
P=C[:,:128]@A@U[:,:12]
print("Class coefficients along frozen filter modes (weight products only)\n",P)
means=np.array([P[g].mean(0) for g in groups])
within=P.copy()
for g in groups: within[g]-=P[g].mean(0)
print("total class energy by mode",np.sum(P*P,axis=0))
print("between-group energy by mode",4*np.sum(means*means,axis=0))
print("within-group energy by mode",np.sum(within*within,axis=0))
print("recipient vs absent mean coefficient by mode",P[K].mean(0)-P[sum(drop,[])].mean(0))
# Compare the directions of covariance excess with existing recipient and absent contrast subspaces.
H=A.T@A
scale=1.1487; offset=.19345
R=H-scale*G-offset*np.eye(128)
er,V=np.linalg.eigh(R); ix=np.argsort(er)[::-1]
print("covariance residual eigenvalues",er[ix][:12],er[:6])
print("top residual directions' class coefficients\n",C[:,:128]@A@V[:,ix[:5]])
