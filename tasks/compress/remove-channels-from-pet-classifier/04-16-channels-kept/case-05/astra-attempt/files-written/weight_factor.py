
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
class WeightFactorization:
    def __init__(self,N,V,orders=(1,2,4,6),coeff=(1.,.4,.03,.01),ridge=0.002):
        self.N=N; self.V=V
        self.orders=np.array(orders); self.coeff=np.array(coeff); self.ridge=ridge
        self.K0=self.kernel(N@N.T)
        self.target=float(np.sum((V.T@V)*self.K0))
    def kernel(self,C,deriv=False):
        out=np.zeros_like(C)
        for p,a in zip(self.orders,self.coeff):
            if deriv: out+=a*p*C**(p-1)
            else: out+=a*C**p
        return out
    def evaluate(self,X,grad=True):
        X=X.reshape(16,-1)
        norms=np.linalg.norm(X,axis=1,keepdims=True)
        D=X/norms
        cross=self.N@D.T
        selfdot=D@D.T
        Kc=self.kernel(cross)
        Ks=self.kernel(selfdot)+self.ridge*np.eye(16)
        B=self.V@Kc
        E=solve(Ks,B.T,assume_a='pos').T
        val=self.target-float(np.sum(B*E))
        if not grad: return val,D,E
        g=2*((E.T@E)*self.kernel(selfdot,True))@D
        g-=2*((self.V.T@E)*self.kernel(cross,True)).T@self.N
        g=(g-D*np.sum(g*D,axis=1,keepdims=True))/norms
        return val/self.target,g.ravel()/self.target
    def optimize(self,X,maxiter=1800):
        result=minimize(self.evaluate,X.ravel(),jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=2e-13,gtol=1e-8,maxcor=25,maxls=40))
        val,D,E=self.evaluate(result.x,False)
        return val,D,E,result
    def errors(self,D,E):
        c=self.N@D.T; d=D@D.T; a=self.N@self.N.T
        out=[]
        for p,w in zip(self.orders,self.coeff):
            target=np.sum((self.V.T@self.V)*a**p)
            error=target-2*np.sum((self.V.T@E)*c**p)+np.sum((E.T@E)*d**p)
            out.append((int(p),float(target),float(error),float(error/target)))
        return out
def spherical_centers(N,V,rng,k=16):
    weights=np.linalg.norm(V,axis=0)**2
    ids=[int(rng.choice(len(N),p=weights/weights.sum()))]
    for _ in range(1,k):
        dist=np.maximum(0,1-(N@N[ids].T).max(1))
        prob=weights*dist**2
        ids.append(int(rng.choice(len(N),p=prob/prob.sum())))
    D=N[ids].copy()
    for _ in range(100):
        labels=(N@D.T).argmax(1)
        old=D.copy()
        for j in range(k):
            ind=labels==j
            if ind.any():
                d=(weights[ind,None]*N[ind]).sum(0)
                D[j]=d/np.linalg.norm(d)
        if np.linalg.norm(D-old)<1e-8:break
    return D
