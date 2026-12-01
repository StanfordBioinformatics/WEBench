
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
class HybridFactorization:
    def __init__(self,N,V,m,coeff=(.4,.03,.01),orders=(2,4,6),ridge=.002):
        self.N=N;self.V=V;self.m=m;self.k=16-m
        self.coeff=coeff;self.orders=orders;self.ridge=ridge
        self.M=V@N
        self.other=float(np.sum((V.T@V)*self.kernel(N@N.T)))
        self.target=self.other+np.linalg.norm(self.M)**2
    def kernel(self,C,deriv=False):
        out=np.zeros_like(C)
        for p,a in zip(self.orders,self.coeff):
            out+=a*p*C**(p-1) if deriv else a*C**p
        return out
    def evaluate(self,x,grad=True):
        X=x[:self.k*self.N.shape[1]].reshape(self.k,-1)
        S=x[self.k*self.N.shape[1]:].reshape(self.m,-1)
        norms=np.linalg.norm(X,axis=1,keepdims=True)
        D=X/norms
        Sinv=solve(S@S.T,S,assume_a='pos')
        P=S.T@Sinv
        Dp=D-D@P
        Mp=self.M-self.M@P
        c=self.N@D.T; d=D@D.T
        Kc=self.N@Dp.T+self.kernel(c)
        Ks=Dp@D.T+self.kernel(d)+self.ridge*np.eye(self.k)
        B=self.V@Kc
        E=solve(Ks,B.T,assume_a='pos').T
        val=self.other+np.linalg.norm(Mp)**2-np.sum(B*E)
        # Residual linear weight matrix is represented in the row space of S.
        H=(self.M-E@D)@Sinv.T
        if not grad:return float(val),D,E,S,H
        residual=E@Dp-Mp
        gD=2*E.T@residual
        gD+=2*((E.T@E)*self.kernel(d,True))@D
        gD-=2*((self.V.T@E)*self.kernel(c,True)).T@self.N
        gX=(gD-D*np.sum(gD*D,axis=1,keepdims=True))/norms
        Mres=self.M-E@D
        gS=-2*(Sinv@Mres.T)@(Mres-Mres@P)
        g=np.concatenate((gX.ravel(),gS.ravel()))
        return float(val/self.target),g/self.target
    def optimize(self,D,S,maxiter=1800):
        x=np.concatenate((D.ravel(),S.ravel()))
        result=minimize(self.evaluate,x,jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=2e-13,gtol=1e-8,maxcor=30,maxls=40))
        val,D,E,S,H=self.evaluate(result.x,False)
        # Orthonormal coordinates for the linear subspace.
        _,_,S=np.linalg.svd(S,full_matrices=False)
        H=(self.M-E@D)@S.T
        return val,D,E,S,H,result
