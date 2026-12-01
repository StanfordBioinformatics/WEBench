# WHY: Use untouched-layer weight relations as controls for the conv5-specific anomaly.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
F=w["fc2_w"];H=w["fc1_w"];A=w["conv6_w"].sum((2,3));B=w["conv5_w"].sum((2,3))
D6=(F-F.mean(0))@H;D5=D6@A
D5/=np.linalg.norm(D5,axis=1,keepdims=True)
C=np.zeros((96,96));cs=w["conv4_w"].sum((2,3))
for g in range(4):C[g*24:(g+1)*24,g*24:(g+1)*24]=cs[g*24:(g+1)*24]
def center(M,b,prior,ridge):
    n=M.shape[1];X=np.column_stack([M,-np.ones(M.shape[0])])
    rp=np.r_[np.full(n,ridge),.01*ridge];pr=np.r_[np.full(n,prior),-.1]
    sol=lsq_linear(np.vstack([X,np.diag(np.sqrt(rp))]),np.r_[-b,np.sqrt(rp)*pr],
       bounds=(np.r_[np.full(n,.05),-1.],np.r_[np.full(n,2.),1.])).x
    return sol[:-1],sol[-1]
m4,_=center(C,w["conv4_b"],.4,1.)
Q=np.column_stack([D5.T,np.ones(128)])
for reg6 in [.1,1.,10.]:
    m5,c=center(A,w["conv6_b"],.4,reg6)
    print("\nconv6 ridge",reg6,"inferred centering range",np.round(np.quantile(m5,[0,.25,.5,.75,1]),3),"common shift",round(c,3))
    for slope in [0.,1.,2.]:
      r=w["conv5_b"]+B@(m4+.1)-slope*(m5-.4)
      for ridge in [.01,.1,1.]:
        coef=np.linalg.solve(Q.T@Q+np.diag(np.r_[np.full(16,ridge),1e-6]),Q.T@r)[:16]
        coef-=coef.mean()
        print("bias prior slope/ridge",slope,ridge,np.round(coef,2),"low",np.argsort(coef)[:5])
def gramreport(K1,K2,D,label):
    K1=K1/np.sqrt(np.outer(np.diag(K1),np.diag(K1)))
    K2=K2/np.sqrt(np.outer(np.diag(K2),np.diag(K2)))
    off=~np.eye(len(K1),dtype=bool)
    scale=np.sum(K1[off]*K2[off])/np.sum(K2[off]**2)
    R=K1-scale*K2;D=D/np.linalg.norm(D,axis=1,keepdims=True)
    s=np.einsum("ji,ik,jk->j",D,R,D)
    print(label,"residual",np.round(s,3),"low",np.argsort(s)[:6])
C6=w["conv6_w"].reshape(128,-1)
gramreport(C6@C6.T,H.T@H,D6,"untouched conv6/fc1")
gramreport(H@H.T,F.T@F,F-F.mean(0),"untouched fc1/fc2")
