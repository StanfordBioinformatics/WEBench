# WHY: Extend the weight-tensor decomposition with bias-dependent analytic tensor coefficients.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
D=np.load("/work/tensor_problem.npz")
beta=np.array(W["bn6_beta"],dtype=np.float64)
np.save("/work/source_beta.npy",beta)
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from math import factorial
def coefficients(t,degree=6):
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    out=[ndtr(t)]
    deriv=[phi]
    # Probabilists' Hermite polynomials H_0 through H_(degree-1).
    H=[np.ones_like(t),t]
    for n in range(1,degree):
        H.append(t*H[-1]-n*H[-2])
    for d in range(2,degree+1):
        out.append(((-1)**d)*phi*H[d-2]/np.sqrt(factorial(d)))
        deriv.append(((-1)**(d+1))*phi*H[d-1]/np.sqrt(factorial(d)))
    return np.array(out),np.array(deriv)
class BiasProblem:
    def __init__(self):
        d=np.load("/work/tensor_problem.npz")
        for k in d.files: setattr(self,k,d[k])
        self.degree=6
        self.source_t=np.load("/work/source_beta.npy")/self.norm
        self.cs=coefficients(self.source_t,self.degree)[0]
        SS=self.HE@self.U.T
        Kss=np.zeros((128,128))
        for j in range(self.degree):
            Kss+=self.cs[j,:,None]*self.cs[j,None,:]*np.mean(SS**(j+1),axis=0)
        self.const=float(np.sum((self.Target.T@self.Target)*Kss))
        self.ridge=2e-6
    def calc(self,z,detail=False):
        Z=z[:1536].reshape(12,128)
        t=z[1536:]
        zn=np.linalg.norm(Z,axis=1,keepdims=True)
        R=Z/zn
        cc,dc=coefficients(t,self.degree)
        SC=self.HE@R.T
        RE=np.matmul(R,self.E)
        CC=np.matmul(RE,R.T)
        Ksc=np.zeros((128,12));Kcc=np.zeros((12,12))
        dsc=np.zeros_like(SC);dcc=np.zeros_like(CC)
        tsc=np.zeros((128,12));tcc=np.zeros((12,12))
        scpow=np.ones_like(SC);ccpow=np.ones_like(CC)
        for j in range(self.degree):
            p=j+1
            cfsc=self.cs[j,:,None]*cc[j,None,:]
            cfcc=cc[j,:,None]*cc[j,None,:]
            dsc+=p*cfsc[None,:,:]*scpow
            dcc+=p*cfcc[None,:,:]*ccpow
            scpow=scpow*SC;ccpow=ccpow*CC
            mean_sc=np.mean(scpow,axis=0)
            mean_cc=np.mean(ccpow,axis=0)
            Ksc+=cfsc*mean_sc
            Kcc+=cfcc*mean_cc
            tsc+=self.cs[j,:,None]*dc[j,None,:]*mean_sc
            tcc+=cc[j,:,None]*dc[j,None,:]*mean_cc
        Kcc=(Kcc+Kcc.T)*.5
        Kreg=Kcc+self.ridge*np.eye(12)
        D=self.Target@Ksc
        P=cho_solve(cho_factor(Kreg,lower=True,check_finite=False),D.T,check_finite=False).T
        loss=(self.const-np.sum(P*D))/self.const
        cross=self.Target.T@P
        gram=P.T@P
        g=-2*np.mean(np.matmul((cross[None,:,:]*dsc).transpose(0,2,1),self.HE),axis=0)
        RET=np.matmul(R,self.E.transpose(0,2,1))
        g+=2*np.mean(np.matmul(gram[None,:,:]*dcc,RET),axis=0)
        g=(g-R*np.sum(g*R,axis=1,keepdims=True))/zn/self.const
        gt=(-2*np.sum(cross*tsc,axis=0)+2*np.sum(gram*tcc,axis=0))/self.const
        if detail:return loss,R,t,P/self.outscale[:,None],Kcc
        return loss,np.r_[g.ravel(),gt]
'''
open("/work/bias_opt.py","w").write(code)
from bias_opt import BiasProblem
prob=BiasProblem()
R=np.load("/work/tensor_seed43.npz")["R"]
z=np.r_[R.ravel(),np.full(12,.5)]
f,g=prob.calc(z)
rng=np.random.default_rng(381)
v=rng.normal(size=z.size);v/=np.linalg.norm(v)
ep=1e-5
fd=(prob.calc(z+ep*v)[0]-prob.calc(z-ep*v)[0])/(2*ep)
print("target tensor norm",prob.const,"initial error",f)
print("gradient analytic/numerical",g@v,fd)
