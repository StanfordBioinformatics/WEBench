
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
class PooledFactorization:
    def __init__(self,N,V,Rpq,coeff,m=0,orders=(2,4,6),ridge=.0003):
        self.N=N;self.V=V;self.m=m;self.k=16-m
        self.coeff=np.asarray(coeff);self.orders=orders;self.ridge=ridge
        self.R=Rpq.reshape(-1,N.shape[1],N.shape[1])
        self.Rbar=self.R.mean(0)
        self.NR=np.matmul(N,self.R)
        self.M=V@N
        self.K0=self.kernel(np.matmul(self.NR,N.T)).mean(0)
        self.other=float(np.sum((V.T@V)*self.K0))
        self.target=self.other+float(np.sum((self.M@self.Rbar)*self.M))
    def kernel(self,C,deriv=False):
        result=np.zeros_like(C)
        for p,c in zip(self.orders,self.coeff):
            result+=c*p*C**(p-1) if deriv else c*C**p
        return result
    def evaluate(self,x,grad=True):
        d=self.N.shape[1]
        X=x[:self.k*d].reshape(self.k,d)
        norms=np.linalg.norm(X,axis=1,keepdims=True)
        D=X/norms
        if self.m:
            S=x[self.k*d:].reshape(self.m,d)
            SR=S@self.Rbar
            invSR=solve(SR@S.T,SR,assume_a='pos')
            Rproj=self.Rbar-SR.T@invSR
        else:
            S=np.zeros((0,d));Rproj=self.Rbar
        c=np.matmul(self.NR,D.T)
        DR=np.matmul(D,self.R)
        g=np.matmul(DR,D.T)
        Kc=self.N@Rproj@D.T+self.kernel(c).mean(0)
        Ks=D@Rproj@D.T+self.kernel(g).mean(0)+self.ridge*np.eye(self.k)
        B=self.V@Kc
        E=solve(Ks,B.T,assume_a='pos').T
        val=self.other+np.sum((self.M@Rproj)*self.M)-np.sum(B*E)
        Mres=self.M-E@D
        H=Mres@invSR.T if self.m else np.zeros((self.V.shape[0],0))
        if not grad:return float(val),D,E,S,H
        gD=2*E.T@(E@D-self.M)@Rproj
        cross_deriv=(self.V.T@E)[None,:,:]*self.kernel(c,True)
        gD-=2*np.matmul(cross_deriv.transpose(0,2,1),self.NR).mean(0)
        student_deriv=(E.T@E)[None,:,:]*self.kernel(g,True)
        DRT=np.matmul(D,self.R.transpose(0,2,1))
        gD+=2*np.matmul(student_deriv,DRT).mean(0)
        gX=(gD-D*np.sum(gD*D,axis=1,keepdims=True))/norms
        if self.m:
            residual=Mres-H@S
            gS=-2*H.T@residual@self.Rbar
        else:gS=np.zeros((0,d))
        gradient=np.r_[gX.ravel(),gS.ravel()]
        return float(val/self.target),gradient/self.target
    def optimize(self,D,S,maxiter=1200):
        x=np.r_[D.ravel(),S.ravel()]
        result=minimize(self.evaluate,x,jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=3e-12,gtol=2e-8,maxcor=25,maxls=35))
        val,D,E,S,H=self.evaluate(result.x,False)
        if self.m:
            _,_,S=np.linalg.svd(S,full_matrices=False)
            H=(self.M-E@D)@self.Rbar@S.T@np.linalg.inv(S@self.Rbar@S.T)
        return val,D,E,S,H,result
    def original_factors(self,D,S,V):
        if self.m:
            SR=S@self.Rbar
            invSR=solve(SR@S.T,SR,assume_a='pos')
            Rp=self.Rbar-SR.T@invSR
        else:Rp=self.Rbar
        c=np.matmul(self.NR,D.T)
        g=np.matmul(np.matmul(D,self.R),D.T)
        Kc=self.N@Rp@D.T+self.kernel(c).mean(0)
        Ks=D@Rp@D.T+self.kernel(g).mean(0)+self.ridge*np.eye(self.k)
        E=solve(Ks,(V@Kc).T,assume_a='pos').T
        H=(V@self.N-E@D)@invSR.T if self.m else np.zeros((V.shape[0],0))
        return E,H
