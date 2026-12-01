# WHY: Compare weight-derived positive-semidefinite metrics against stored BN variances; no inputs or network evaluations are used.
import numpy as np
from scipy.optimize import nnls
W=np.load("/work/source_weights.npz")
C=W["conv6_w"].astype(float).reshape(128,128,7)
Q=W["conv5_w"].astype(float).reshape(128,-1)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
G=Q@Q.T
gam=W["bn5_gamma"].astype(float)
D=np.diag(gam**2)
Gs=[D,G*gam[:,None]*gam[None,:],(G**2)*gam[:,None]*gam[None,:]]
names=["diagonal","conv5_gram","conv5_gram_squared"]
v=W["bn6_var"].astype(float)
basis=[]; lab=[]
for typ,S in enumerate(Gs):
    for rho in [0,.3,.6,.85,1]:
        T=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
        B=np.einsum('icr,cd,rs,jds->ij',C,S,T,C,optimize=True)
        z=np.diag(B)
        alpha=z@v/(z@z)
        rel=np.linalg.norm(alpha*z-v)/np.linalg.norm(v)
        print(names[typ],rho,"scale",round(alpha,5),"relative BN-variance residual",round(rel,5),
              "correlation",round(np.corrcoef(z,v)[0,1],4))
        basis.append(B); lab.append((typ,rho))
X=np.stack([np.diag(B) for B in basis],axis=1)
# A small ridge stabilizes the nonnegative decomposition of the stored variance array.
Xs=X/np.linalg.norm(X,axis=0)
coef,res=nnls(np.vstack([Xs,.02*np.eye(len(basis))]), np.r_[v,np.zeros(len(basis))])
coef=coef/np.linalg.norm(X,axis=0)
print("NNLS relative residual",np.linalg.norm(X@coef-v)/np.linalg.norm(v))
print("metric coefficients",[(lab[i],float(c)) for i,c in enumerate(coef) if c>1e-5])
K=sum(c*B for c,B in zip(coef,basis))
K=K/np.sqrt(np.diag(K))[:,None]/np.sqrt(np.diag(K))[None,:]
for label,M in [("raw",C.reshape(128,-1)@C.reshape(128,-1).T),("metric",K)]:
    M=M/np.sqrt(np.diag(M))[:,None]/np.sqrt(np.diag(M))[None,:]
    E=np.linalg.eigvalsh(M)[::-1]
    print(label,"top eig",np.round(E[:20],4),"rank10/20 energy",E[:10].sum()/E.sum(),E[:20].sum()/E.sum())
    V=W["fc1_w"]*W["bn6_gamma"][None,:]
    J=V.T@V
    print(label,"degree 0,1,2,4 tensor norms",[np.sum(J*M**p) for p in [0,1,2,4]])
np.savez("/work/weight_metric.npz",K=K,coef=coef,labels=np.array(lab),G5=G)
