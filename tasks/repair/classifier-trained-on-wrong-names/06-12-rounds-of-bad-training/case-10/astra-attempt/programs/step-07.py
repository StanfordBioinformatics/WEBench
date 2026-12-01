# WHY: Construct and measure a weight-only inverse-shear design; compare structural Gram alignment, not network behavior.
import numpy as np
w=np.load('/work/weights.npz'); A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]; sinks=[7,4,2]
H=np.eye(12)-np.ones((12,12))/12
t=np.ones(12);t[sinks]=-3;t/=6
C=(H-np.outer(t,t))@B
D=np.stack([C[g].mean(0) for g in groups])
Z=C[sinks]-D
PD=D.T@np.linalg.pinv(D@D.T)@D
Zperp=Z@(np.eye(128)-PD)
R=D@A
PR=R.T@np.linalg.pinv(R@R.T)@R
dual=Zperp.T@np.linalg.pinv(Z@Zperp.T)
E=dual@(Z@A@PR)
print("rank and norm shear",np.linalg.matrix_rank(E,tol=1e-9),np.linalg.norm(E))
print("D preservation",np.linalg.norm(D@E))
print("Z group cancellation",np.linalg.norm(Z@(A-E)@PR))
print("Z raw norm",np.linalg.norm(Z,axis=1))
print("Zperp norm",np.linalg.norm(Zperp,axis=1))
print("Z A norms before/after",np.linalg.norm(Z@A,axis=1),np.linalg.norm(Z@(A-E),axis=1))
K=w['conv6_w'].reshape(128,-1); K=K@K.T
I=np.eye(128)
def metrics(F):
    J=F.T@F
    X=np.stack([K.flatten(),I.flatten()],1)
    coef=np.linalg.lstsq(X,J.flatten(),rcond=None)[0]
    err=np.linalg.norm(J-coef[0]*K-coef[1]*I)
    cos=np.sum(J*K)/(np.linalg.norm(J)*np.linalg.norm(K))
    return coef,err,cos,np.linalg.norm(F)
for lam in [-.25,0,.25,.5,.75,1,1.25]:
    F=A-lam*E
    print("lambda",lam,"metrics",metrics(F),"top A singular",np.linalg.svd(F,compute_uv=False)[:8])
print("raw Z group leakage",Z@D.T)
print("fc1 Z group leakage",Z@(A@A.T)@D.T)
print("trunk-weighted Z group leakage",Z@A@K@A.T@D.T)
print("fc1 corrected leakage",Z@((A-E)@(A-E).T)@D.T)
# Save the analytic components for further weight-only inspection.
np.savez('/work/shear_components.npz',C=C,D=D,Z=Z,E=E,dual=dual,PR=PR)
