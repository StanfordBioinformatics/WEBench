
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
S=np.load("/work/tensor_setup.npz")
U=S["U"]; F=S["F"]; L=S["L"]; coef=S["coef"]; cn=S["cn"]
Z=np.array([L@(F*c[None,:]) for c in coef])
R=U@U.T
const=sum(np.sum((z.T@z)*R**p) for p,z in enumerate(Z,1))
ridge=1e-7
def calc(x, details=False):
    X=x.reshape(20,128)
    norm=np.linalg.norm(X,axis=1,keepdims=True)
    V=X/norm
    P=U@V.T; Q=V@V.T
    K=sum(c*c*Q**p for p,c in enumerate(cn,1))+ridge*np.eye(20)
    H=sum(c*z@(P**p) for p,(z,c) in enumerate(zip(Z,cn),1))
    fac=cho_factor(K,lower=True,check_finite=False)
    B=cho_solve(fac,H.T,check_finite=False).T
    loss=const-np.sum(H*B)
    DP=sum(-2*c*p*(P**(p-1))*(z.T@B)
           for p,(z,c) in enumerate(zip(Z,cn),1))
    BB=B.T@B
    DQ=sum(c*c*p*(Q**(p-1))*BB for p,c in enumerate(cn,1))
    G=DP.T@U+2*DQ@V
    G=(G-np.sum(G*V,axis=1,keepdims=True)*V)/norm
    if details:
        H0=sum(c*(F*a[None,:])@(P**p)
               for p,(a,c) in enumerate(zip(coef,cn),1))
        Bout=cho_solve(fac,H0.T,check_finite=False).T
        losses=[]
        for p,(z,c) in enumerate(zip(Z,cn),1):
            losses.append(float(np.sum((z.T@z)*R**p)
                          -2*c*np.sum((z.T@B)*(P**p))
                          +c*c*np.sum(BB*(Q**p))))
        return loss,V,Bout,np.array(losses)
    return loss,G.ravel()
def initialization(seed):
    rng=np.random.default_rng(seed)
    weights=np.sum(Z[0]**2,axis=0)
    inds=[int(rng.choice(128,p=weights/weights.sum()))]
    for j in range(1,20):
        dist=np.maximum(1-np.max(R[:,inds],axis=1),0)
        prob=weights*dist**2
        prob[inds]=0
        inds.append(int(rng.choice(128,p=prob/prob.sum())))
    V=U[inds].copy()
    for _ in range(25):
        lab=np.argmax(U@V.T,axis=1)
        for j in range(20):
            ix=np.where(lab==j)[0]
            if len(ix):
                V[j]=weights[ix]@U[ix]
                V[j]/=np.linalg.norm(V[j])
    return V
