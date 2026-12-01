# WHY: Recover the input correlations by solving analytic Gaussian moment equations against the supplied normalization constants.
from pathlib import Path
src=r'''
import numpy as np
from scipy.special import ndtr
class Moments:
    def __init__(self,W,order=64):
        dat=np.load("/work/basis.npz")
        N=dat["N"]; pair=dat["pairs"]
        self.pair=pair; self.L=dat['L']
        self.i,self.j=i,j=np.tril_indices(N.shape[0])
        al,bt=pair.T
        self.r0=(N@N.T)[i,j]
        self.dr=N[i][:,al]*N[j][:,bt]+N[i][:,bt]*N[j][:,al]
        s=np.abs(W["g1"]); a=W["be1"]/s
        p=ndtr(a); pdf=np.exp(-a*a/2)/np.sqrt(2*np.pi)
        self.stdmean=pdf+a*p
        self.mean=s*self.stdmean
        self.aa,self.bb=A,B=a[i],a[j]
        self.prod=A*B; self.diff2=(A-B)**2
        self.mm=self.stdmean[i]*self.stdmean[j]
        self.pp=p[i]*p[j]
        self.ss=s[i]*s[j]
        self.q=(W["W2"][:,i]*W["W2"][:,j]*np.where(i==j,1.,2.)*self.ss)/W["v2"][:,None]
        self.lo=np.minimum(A,B); self.hi=np.maximum(A,B)
        self.edge_f1=(1.+self.prod)*ndtr(self.lo)+self.hi*np.exp(-self.lo**2/2)/np.sqrt(2*np.pi)-self.mm
        self.edge_d1=ndtr(self.lo)
        self.edge_dm=np.maximum(0.,p[j]-ndtr(-A))
        self.edge_fm=np.where(B>-A,(self.prod-1.)*self.edge_dm + B*pdf[i]+A*pdf[j],0.)-self.mm
        nodes,w=np.polynomial.legendre.leggauss(order)
        self.nodes=(nodes+1.)/2.
        self.intw=w/(4*np.pi) # 1/(2pi) and interval remapping
        self.prev=None
    def covpairs(self,theta):
        r=self.r0+self.dr@theta
        rlim=np.clip(r,-1.,1.)
        phi=np.arcsin(rlim)
        ang=phi[:,None]*self.nodes
        sv=np.sin(ang)
        # a^2 + b^2 - 2ab sin(t) = (a-b sin(t))^2 + b^2 cos(t)^2
        e=np.exp(-.5*(((self.aa[:,None]-self.bb[:,None]*sv)/np.cos(ang))**2+self.bb[:,None]**2))
        d=self.pp+phi*(e@self.intw)
        f=rlim*self.pp+phi*((e*(rlim[:,None]-sv))@self.intw)
        pos=r>=1.-1e-14; neg=r<=-1.+1e-14
        f=np.where(pos,self.edge_f1+(r-1)*self.edge_d1,np.where(neg,self.edge_fm+(r+1)*self.edge_dm,f))
        d=np.where(pos,self.edge_d1,np.where(neg,self.edge_dm,d))
        return f,d
    def calc(self,theta):
        if self.prev is None or not np.array_equal(self.prev,theta):
            f,d=self.covpairs(theta)
            self.ff=self.q@f-1.
            self.jj=(self.q*d)@self.dr
            self.prev=theta.copy()
        return self.ff,self.jj
    def full(self,theta):
        f,d=self.covpairs(theta); i,j=self.i,self.j
        S=np.eye(12); S[self.pair[:,0],self.pair[:,1]]=theta; S[self.pair[:,1],self.pair[:,0]]=theta
        C=np.zeros((len(self.mean),len(self.mean)))
        C[i,j]=C[j,i]=f*self.ss
        return S,C
'''
Path("/work/moments.py").write_text(src)
import sys
sys.path.insert(0,"/work")
from moments import Moments
from scipy.optimize import least_squares
import numpy as np
M=Moments(W)
x0=np.zeros(M.pair.shape[0])
f,J=M.calc(x0)
print("initial residual rms",np.mean(f*f)**.5,"Jacobian singular values",np.linalg.svd(J,compute_uv=False))
sol=least_squares(lambda t:M.calc(t)[0],x0,jac=lambda t:M.calc(t)[1],
                  method="trf",gtol=1e-13,ftol=1e-14,xtol=1e-14,max_nfev=500)
t=sol.x
S,C=M.full(t)
print("solve",sol.message,"evaluations",sol.nfev,"max/rms relative v2 discrepancy",np.max(abs(sol.fun)),np.mean(sol.fun**2)**.5)
print("block-whitened covariance eig",np.linalg.eigvalsh(S))
print("m2 discrepancy",np.max(np.abs(W["W2"]@M.mean+W["b2"]-W["m2"])))
np.save("/work/cross.npy",t)
