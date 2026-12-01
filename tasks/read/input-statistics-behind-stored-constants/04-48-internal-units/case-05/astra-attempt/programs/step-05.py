# WHY: Build positive-definite covariance parameterization and analytic derivatives of Gaussian population variances.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from moment_solver import MomentEquations

class CholeskyMoments:
    def __init__(self,nquad=96):
        self.eq=MomentEquations(nquad)
        W=self.eq.W
        self.W=W
        self.i,self.j=self.eq.i,self.eq.j
        self.ui,self.uj=np.triu_indices(12)
        self.li,self.lj=np.tril_indices(12)
        self.ld=self.li==self.lj
        self.F=W["W1"]*(W["g1"]/np.sqrt(W["v1"]))[:,None]
        self.D=(self.F[:,self.ui]*self.F[:,self.uj]
                *np.where(self.ui==self.uj,1.,2.))
        self.C=(self.F[self.i[:,None],self.ui]*self.F[self.j[:,None],self.uj]
                + self.F[self.i[:,None],self.uj]*self.F[self.j[:,None],self.ui])
        self.C[:,self.ui==self.uj]*=.5
        V=W["W2"]
        self.M=2*V[:,self.i]*V[:,self.j]
        self.Vsq=V*V
        self.diagtarget=W["g1"]**2

    def encode(self,S):
        L=np.linalg.cholesky(S)
        x=L[self.li,self.lj].copy()
        x[self.ld]=np.log(x[self.ld])
        return x

    def decode(self,x):
        L=np.zeros((12,12))
        L[self.li,self.lj]=x
        L[self.li[self.ld],self.lj[self.ld]]=np.exp(x[self.ld])
        return L,L@L.T

    def evaluate(self,x,jac=True):
        L,S=self.decode(x)
        V=self.F@S@self.F.T
        d=np.diag(V)
        s=np.sqrt(d)
        a=self.W["be1"]/s
        phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
        Phi=ndtr(a)
        mean=phi+a*Phi
        var=(1+a*a)*Phi+a*phi-mean*mean
        i,j=self.i,self.j
        rho=np.clip(V[i,j]/(s[i]*s[j]),-1,1)
        eq=self.eq
        eq.aa,eq.bb=a[i],a[j]
        eq.pa,eq.pb=phi[i],phi[j]
        eq.P0=Phi[i]*Phi[j]
        eq.meanprod=mean[i]*mean[j]
        covstd,P=eq.pair_moments(rho)
        cov=s[i]*s[j]*covstd
        pred=self.Vsq@(d*var)+self.M@cov
        res1=d/self.diagtarget-1
        res2=pred/self.W["v2"]-1
        res=np.concatenate([res1,res2])
        if not jac:
            return res
        c=np.sqrt(np.maximum(0,1-rho*rho))
        da=a[j]-rho*a[i]
        db=a[i]-rho*a[j]
        def positive_mean(delt):
            t=np.divide(delt,c,out=np.zeros_like(c),where=c>1e-12)
            ans=c*np.exp(-t*t/2)/np.sqrt(2*np.pi)+delt*ndtr(t)
            return np.where(c>1e-12,ans,np.maximum(delt,0))
        di=.5*(s[j]/s[i])*phi[i]*(positive_mean(da)-mean[j])
        dj=.5*(s[i]/s[j])*phi[j]*(positive_mean(db)-mean[i])
        gd=self.Vsq*(Phi-mean*phi)[None,:]
        for k in range(48):
            mi=i==k; mj=j==k
            gd[:,k]+=self.M[:,mi]@di[mi]+self.M[:,mj]@dj[mj]
        Jq2=(gd@self.D+(self.M*P[None,:])@self.C)/self.W["v2"][:,None]
        Jq1=self.D/self.diagtarget[:,None]
        Jq=np.concatenate([Jq1,Jq2],axis=0)
        G=np.zeros((len(res),12,12))
        G[:,self.ui,self.uj]=Jq*np.where(self.ui==self.uj,1.,.5)
        G[:,self.uj,self.ui]=G[:,self.ui,self.uj]
        GL=2*G@L
        Jx=GL[:,self.li,self.lj]
        Jx[:,self.ld]*=L[self.li[self.ld],self.lj[self.ld]][None,:]
        return res,Jx
'''
Path("/work/cholesky_solver.py").write_text(code)
import sys, numpy as np
sys.path.insert(0,"/work")
from moment_solver import MomentEquations
from cholesky_solver import CholeskyMoments
c=CholeskyMoments(128)
x=c.encode(c.eq.S0)
r,J=c.evaluate(x)
old=MomentEquations(128).evaluate(np.zeros(58),False)
print("initial first-layer relative error",np.max(np.abs(r[:48])))
print("agreement with fixed-variance equations",np.max(np.abs(r[48:]-old)))
for k in [0,1,2,19,39,57,77]:
    dx=np.zeros(78); dx[k]=1e-6
    fd=(c.evaluate(x+dx,False)-c.evaluate(x-dx,False))/(2e-6)
    print("Cholesky Jacobian finite-difference check",k,np.max(np.abs(fd-J[:,k])))
print("Jacobian singular extremes",np.linalg.svd(J,compute_uv=False)[[0,-1]])
