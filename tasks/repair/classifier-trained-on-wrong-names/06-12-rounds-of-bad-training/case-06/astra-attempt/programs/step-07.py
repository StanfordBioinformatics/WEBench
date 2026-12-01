# WHY: Analyze low-rank suppression removal and a partial cross-layer covariance correction, solely in weight space.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
z=np.load("/work/weight_geometry.npz"); G=z["G"]; S=z["S"]; D=z["D"]; L=z["L"]
P0=np.eye(128)-np.ones((128,128))/128
Ac=A@P0
U,s,_=np.linalg.svd(Ac,full_matrices=False)
F=(U*np.maximum(1-1.4/(s*s+1e-20),0))@U.T
Bc=B-B.mean(0)
R=Bc@(np.eye(128)-F)
ur,sr,vr=np.linalg.svd(R,full_matrices=False)
Bfix=Bc-sr[0]*np.outer(ur[:,0],vr[0])
print("residual B singulars",sr)
print("leading row coefficients",sr[0]*ur[:,0])
print("shared direction sum, min,max",vr[0].sum(),vr[0].min(),vr[0].max())
print("rank-one repaired B row means",Bfix.mean(1))
print("rank-one repaired B row norms",np.linalg.norm(Bfix,axis=1))
print("repaired exceptional column 69",Bfix[:,69])
# Centered healthy-convolution subspace and its covariance metric.
Qc,sc,_=np.linalg.svd(P0@C,full_matrices=False)
print("centered conv6 spectrum",sc[:18])
Q=Qc[:,:11]; X=A@Q; M=X.T@X
# Estimate the scale from weaker modes (between-weight least squares).
coef=np.linalg.lstsq(np.c_[sc[4:11]**2,np.ones(7)],np.diag(M)[4:11],rcond=None)[0]
print("centered covariance fit",coef)
K=np.diag(np.maximum(coef[0]*sc[:11]**2+coef[1],0.2))
kh=np.sqrt(np.diag(K)); ki=1/kh
E,H=eigh((ki[:,None]*M)*ki[None,:])
print("centered generalized spectrum",E)
# A half-strength log-covariance correction: generalized eigenvalues E -> sqrt(E).
T=(ki[:,None]*((H*(E**(-.25)))@H.T))*kh[None,:]
Afix=A+X@(T-np.eye(11))@Q.T
print("A correction norm",np.linalg.norm(Afix-A),"A original norm",np.linalg.norm(A))
print("A corrected top singulars",np.linalg.svd(Afix,compute_uv=False)[:15])
print("max A row-sum change",np.max(abs((Afix-A).sum(1))))
# Remove excess group evidence from retained-vs-suppressed contrasts.
Hg=np.array([[1,-1,0],[1,1,-2]],float); Hg/=np.linalg.norm(Hg,axis=1)[:,None]
Gb=Hg@G@Bfix
metric=Ac@Ac.T
reg=(S@Bfix@metric@Gb.T)@np.linalg.inv(Gb@metric@Gb.T)
print("survivor-group regression",reg)
Bsep=Bfix-S.T@reg@Gb
print("S pre/post degroup norms through centered A",np.linalg.norm(S@Bfix@Ac,axis=1),np.linalg.norm(S@Bsep@Ac,axis=1))
print("D norms through centered A",np.linalg.norm(D@Bsep@Ac,axis=1))
scale=np.sqrt(np.mean(np.linalg.norm(D@Bsep@Ac,axis=1).reshape(3,2)**2,axis=1))/np.linalg.norm(S@Bsep@Ac,axis=1)
print("within-group scale estimates",scale)
print("separated row means",Bsep.mean(1))
np.savez("/work/repair_analysis2.npz",Afix=Afix,Bfix=Bfix,Bsep=Bsep,Q=Q,T=T,F=F,ur=ur,sr=sr,vr=vr,reg=reg,scale=scale,coef=coef)
