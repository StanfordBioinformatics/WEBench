# WHY: Implement and verify gradients for a weight-only tensor decomposition of layer 6 and fc1.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm
from math import factorial
from scipy.linalg import cho_factor, cho_solve
W=np.load('/work/source_weights.npz')
S=np.load('/work/structure.npz')
MET=np.load('/work/metrics.npz')
A=S['A']; b=S['b']; B=S['B']
gam=W['bn6_gamma']; beta=W['bn6_beta']
def coeff(t,degree=8):
    t=np.asarray(t)
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.empty((len(t),degree))
    c[:,0]=ndtr(t)
    for r in range(2,degree+1):
        c[:,r-1]=ph*eval_hermitenorm(r-2,-t)/np.sqrt(float(factorial(r)))
    return c
def mean_coeff(t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
class Problem:
    def __init__(self,metric='mixed',degree=8,ridge=1e-5,output_mix=1.0):
        self.degree=degree; self.ridge=ridge
        G=MET[metric]
        e,v=np.linalg.eigh(G)
        self.root=(v*np.sqrt(e)[None,:])@v.T
        self.invroot=(v/np.sqrt(e)[None,:])@v.T
        self.U=self.root/gam[:,None]
        self.V=B*gam[None,:]
        F=W['fc2_w']-W['fc2_w'].mean(0,keepdims=True)
        H=F.T@F
        Q=output_mix*H+np.diag(np.diag(H))
        Q/=np.trace(Q)/128
        self.qroot=np.linalg.cholesky(Q).T
        self.Vq=self.qroot@self.V
        self.sc=coeff(beta/gam,degree)
        self.t0=float(np.median(beta/gam))
        self.cc=coeff(np.array([self.t0]),degree)[0]
        self.SG=self.Vq.T@self.Vq
        C=self.U@self.U.T
        K=np.zeros_like(C)
        for r in range(1,degree+1):
            K+=self.sc[:,r-1,None]*self.sc[None,:,r-1]*C**r
        self.const=float(np.sum(self.SG*K))
    def calc(self,flat,details=False):
        raw=flat.reshape(28,-1)
        norms=np.linalg.norm(raw,axis=1,keepdims=True)
        X=raw/norms
        C=X@X.T; Z=X@self.U.T
        K=np.zeros_like(C); KC=np.zeros_like(Z)
        dK=np.zeros_like(C); dKC=np.zeros_like(Z)
        for r in range(1,self.degree+1):
            a=self.cc[r-1]**2
            z=self.cc[r-1]*self.sc[:,r-1][None,:]
            K+=a*C**r
            KC+=z*Z**r
            dK+=r*a*C**(r-1)
            dKC+=r*z*Z**(r-1)
        K+=self.ridge*np.eye(28)
        cf=cho_factor(K,lower=True,check_finite=False)
        R=self.Vq@KC.T
        Dq=cho_solve(cf,R.T,check_finite=False).T
        loss=self.const-float(np.sum(Dq*R))
        M=Dq.T@Dq; N=Dq.T@self.Vq
        grad=2*((M*dK)@X-(N*dKC)@self.U)
        grad=(grad-X*np.sum(grad*X,axis=1,keepdims=True))/norms
        if details:
            D=cho_solve(cf,(self.V@KC.T).T,check_finite=False).T
            L=X@self.invroot
            return dict(loss=loss,X=X,D=D,L=L,cond=np.linalg.cond(K))
        return loss,grad.ravel()
    def init(self,seed):
        rng=np.random.default_rng(seed)
        wt=np.sum(self.Vq*self.Vq,axis=0)
        ids=[int(rng.choice(128,p=wt/wt.sum()))]
        dist=np.full(128,np.inf)
        for k in range(1,28):
            dist=np.minimum(dist,np.maximum(0,1-self.U@self.U[ids[-1]]))
            p=wt*dist
            ids.append(int(rng.choice(128,p=p/p.sum())))
        X=self.U[ids].copy()
        for it in range(60):
            lab=np.argmax(self.U@X.T,axis=1)
            old=X.copy()
            for k in range(28):
                ii=np.where(lab==k)[0]
                if len(ii):
                    X[k]=np.sum(self.U[ii]*wt[ii,None],axis=0)
                    X[k]/=np.linalg.norm(X[k])
            if np.max(np.abs(X-old))<1e-10: break
        return X
    def save(self,flat,path):
        d=self.calc(flat,True)
        L=d['L']; D=d['D']
        # Match the constant tensor separately; this is an analytic coefficient transformation.
        cb=L@(b-beta)+self.t0
        fb=W['fc1_b']+self.V@mean_coeff(beta/gam)-D@mean_coeff(np.full(28,self.t0))
        np.savez(path,conv6_w=(L@A).reshape(28,128,7,1).astype(np.float64),
                 conv6_b=cb.astype(np.float64),fc1_w=D.astype(np.float64),fc1_b=fb.astype(np.float64))
        return d
'''
Path('/work/tensor_factor.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from tensor_factor import Problem
import numpy as np
p=Problem()
x=p.init(0).ravel()
loss,gr=p.calc(x)
print('constant tensor norm2',p.const,'initial residual',loss,'relative',loss/p.const)
rng=np.random.default_rng(123)
for j in rng.choice(len(x),8,replace=False):
    eps=1e-5
    xx=x.copy();xx[j]+=eps
    yy=x.copy();yy[j]-=eps
    fd=(p.calc(xx)[0]-p.calc(yy)[0])/(2*eps)
    print('gradient check',int(j),float(gr[j]),float(fd))
np.save('/work/init_tensor.npy',x)
