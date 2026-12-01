# WHY: Implement a weight-only tensor-factorization objective and its analytic gradient.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

DEGREES=np.array([1,2,4,6,8])
COEFF=np.array([.25,1/(4*np.pi),1/(48*np.pi),1/(160*np.pi),5/(1792*np.pi)])

def kernel(C):
    K=np.zeros_like(C); D=np.zeros_like(C)
    for p,c in zip(DEGREES,COEFF):
        K+=c*C**int(p)
        D+=p*c*C**int(p-1)
    return K,D

class TensorReduce:
    def __init__(self,V,F,k=28,ridge=2e-4):
        _,_,vt=np.linalg.svd(V,full_matrices=False)
        self.basis=vt.T
        self.V=V@self.basis
        self.F=F
        self.n,self.d=self.V.shape
        self.k=k; self.ridge=ridge
        self.norm=np.linalg.norm(self.V,axis=1)
        self.T=self.V/self.norm[:,None]
        self.Kss=(self.norm[:,None]*self.norm[None,:])*kernel(self.T@self.T.T)[0]
        self.H=F.T@F
        self.total=np.sum(self.H*self.Kss)
        self.calls=0
    def calc(self,x,grad=True):
        X=x.reshape(self.k,self.d)
        norms=np.linalg.norm(X,axis=1)
        Q=X/norms[:,None]
        Cs=self.T@Q.T
        Cc=Q@Q.T
        Ks,Ds=kernel(Cs); Kc,Dc=kernel(Cc)
        Ks=Ks*self.norm[:,None]
        Kcr=Kc+self.ridge*np.eye(self.k)
        D=self.F@Ks
        C=cho_solve(cho_factor(Kcr,lower=True),D.T).T
        loss=self.total-np.sum(D*C)
        if not grad: return loss,Q,C
        Gs=-2*(self.F.T@C)
        Gc=C.T@C
        Gq=(Gs*self.norm[:,None]*Ds).T@self.T
        Gq+=2*(Gc*Dc)@Q
        Gx=(Gq-(Gq*Q).sum(axis=1)[:,None]*Q)/norms[:,None]
        self.calls+=1
        return loss,Gx.ravel()
    def greedy(self):
        # Pivot selection minimizes a quadratic discrepancy between weight tensors.
        selected=[]
        K=self.Kss/(self.norm[:,None]*self.norm[None,:])
        D=self.F@(self.Kss/self.norm[None,:])
        R=K+self.ridge*np.eye(self.n)
        Y=D.copy()
        for _ in range(self.k):
            score=np.sum(Y**2,axis=0)/np.maximum(np.diag(R),1e-12)
            score[selected]=-np.inf
            j=int(np.argmax(score)); selected.append(j)
            r=R[:,j].copy(); den=R[j,j]
            Y-=Y[:,j,None]*(r/den)[None,:]
            R-=np.outer(r,r)/den
        return self.T[selected].copy(),selected
    def optimize(self,X,maxiter=500):
        return minimize(self.calc,X.ravel(),jac=True,method='L-BFGS-B',
                        options={'maxiter':maxiter,'maxcor':25,'ftol':1e-11,
                                 'gtol':2e-6,'maxls':40})
    def export(self,x,A,b,fb,filename,metadata=None):
        loss,Q,C=self.calc(x,grad=False)
        P=Q@np.linalg.pinv(self.V)
        newA=P@A
        newb=P@b
        # Norm-sum correction is a fixed algebraic bias transformation.
        newfb=fb+(self.F@self.norm-C@np.ones(self.k))/np.sqrt(2*np.pi)
        np.savez(filename,conv6_w=newA.reshape(self.k,128,7,1).astype(np.float64),
                 conv6_b=newb.astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=newfb.astype(np.float64))
        return P,C,newfb
'''
Path('/work/tensor_reduce.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from tensor_reduce import TensorReduce
D=np.load('/work/tensor_source.npz')
obj=TensorReduce(D['V'],D['F'])
X,ids=obj.greedy()
print('greedy indices',ids)
print('source tensor norm squared',obj.total)
print('initial residual',obj.calc(X.ravel(),False)[0])
# Numerical differentiation checks an objective made solely from weight products.
rng=np.random.default_rng(47)
x=X.ravel()
f,g=obj.calc(x)
v=rng.normal(size=x.shape); v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.calc(x+eps*v,False)[0]-obj.calc(x-eps*v,False)[0])/(2*eps)
print('gradient check',fd,g@v,'absolute error',abs(fd-g@v))
np.savez('/work/tensor_init.npz',X=X,ids=ids)
