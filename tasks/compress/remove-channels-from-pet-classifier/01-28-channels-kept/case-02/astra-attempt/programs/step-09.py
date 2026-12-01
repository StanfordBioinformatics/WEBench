# WHY: Extend the weight-tensor factorization to adjustable affine offsets and higher tensor degrees; verify its derivatives.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm
from scipy.linalg import cho_factor,cho_solve
from math import factorial
from tensor_factor import Problem,coeff,mean_coeff,W,A,b,B,gam,beta
def deriv_coeff(t,degree):
    t=np.asarray(t)
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.empty((len(t),degree))
    c[:,0]=ph
    for r in range(2,degree+1):
        c[:,r-1]=ph*eval_hermitenorm(r-1,-t)/np.sqrt(float(factorial(r)))
    return c
class AffineProblem(Problem):
    def __init__(self,metric='mixed',degree=24,ridge=1e-5,output_mix=1.,bias_penalty=0.):
        super().__init__(metric,degree,ridge,output_mix)
        self.bias_penalty=bias_penalty
    def calc(self,flat,details=False):
        raw=flat[:28*128].reshape(28,128)
        t=flat[28*128:]
        norms=np.linalg.norm(raw,axis=1,keepdims=True)
        X=raw/norms
        cc=coeff(t,self.degree)
        dc=deriv_coeff(t,self.degree)
        C=X@X.T; Z=X@self.U.T
        K=np.zeros_like(C); KC=np.zeros_like(Z)
        dK=np.zeros_like(C); dKC=np.zeros_like(Z)
        dtK=np.zeros_like(C); dtKC=np.zeros_like(Z)
        cp=np.ones_like(C); zp=np.ones_like(Z)
        for r in range(1,self.degree+1):
            ca=cc[:,r-1]; da=dc[:,r-1]; sa=self.sc[:,r-1]
            a=ca[:,None]*ca[None,:]
            z=ca[:,None]*sa[None,:]
            dK+=r*a*cp; dKC+=r*z*zp
            cp=cp*C; zp=zp*Z
            K+=a*cp;KC+=z*zp
            dtK+=da[:,None]*ca[None,:]*cp
            dtKC+=da[:,None]*sa[None,:]*zp
        K+=self.ridge*np.eye(28)
        cf=cho_factor(K,lower=True,check_finite=False)
        R=self.Vq@KC.T
        Dq=cho_solve(cf,R.T,check_finite=False).T
        penalty=self.bias_penalty*np.sum((t-self.t0)**2)
        loss=self.const-float(np.sum(Dq*R))+penalty
        M=Dq.T@Dq;N=Dq.T@self.Vq
        grad=2*((M*dK)@X-(N*dKC)@self.U)
        grad=(grad-X*np.sum(grad*X,axis=1,keepdims=True))/norms
        gt=2*np.sum(M*dtK,axis=1)-2*np.sum(N*dtKC,axis=1)+2*self.bias_penalty*(t-self.t0)
        if details:
            D=cho_solve(cf,(self.V@KC.T).T,check_finite=False).T
            return dict(loss=loss,penalty=penalty,X=X,t=t,D=D,L=X@self.invroot,cond=np.linalg.cond(K))
        return loss,np.concatenate([grad.ravel(),gt])
    def save(self,flat,path):
        d=self.calc(flat,True);L=d['L'];D=d['D'];t=d['t']
        cb=L@(b-beta)+t
        fb=W['fc1_b']+self.V@mean_coeff(beta/gam)-D@mean_coeff(t)
        np.savez(path,conv6_w=(L@A).reshape(28,128,7,1).astype(np.float64),
                 conv6_b=cb.astype(np.float64),fc1_w=D.astype(np.float64),fc1_b=fb.astype(np.float64))
        return d
'''
Path('/work/affine_tensor.py').write_text(code)
import sys,numpy as np
sys.path.insert(0,'/work')
from affine_tensor import AffineProblem
p=AffineProblem()
x=np.r_[np.load('/work/best_tensor_coords.npy'),np.full(28,p.t0)]
v,g=p.calc(x)
print('degree24 initial loss',v,'relative',v/p.const)
for j in [100,900,2000,3600,3610,3584]:
    ep=1e-5
    xx=x.copy();xx[j]+=ep
    yy=x.copy();yy[j]-=ep
    fd=(p.calc(xx)[0]-p.calc(yy)[0])/(2*ep)
    print('gradient check',j,g[j],fd)
np.save('/work/affine_init.npy',x)
