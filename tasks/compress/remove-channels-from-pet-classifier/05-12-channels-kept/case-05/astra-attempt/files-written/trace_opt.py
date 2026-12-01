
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
class TraceBiasProblem:
    def __init__(self,path="/work/tensor_problem.npz"):
        d=np.load(path)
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
        self.tau=.5
        self.Ediag=self.E.reshape(-1,8,8,128,128)[:,np.arange(8),np.arange(8)].reshape(-1,128,128)
        self.svar=np.einsum("ic,pcd,id->pi",self.U,self.Ediag,self.U)
        self.strace={}
        for degree in [2,4,6]:
            j=degree-1
            self.strace[j]=np.mean(self.svar**(degree//2),axis=0)
            v=self.Target@(self.cs[j]*self.strace[j])
            self.const+=self.tau*np.sum(v*v)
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
        cvar=np.einsum("ic,pcd,id->pi",R,self.Ediag,R)
        ctrace={}
        for degree in [2,4,6]:
            j=degree-1
            ctrace[j]=np.mean(cvar**(degree//2),axis=0)
            a=self.cs[j]*self.strace[j]
            b=cc[j]*ctrace[j]
            db=dc[j]*ctrace[j]
            Ksc+=self.tau*a[:,None]*b[None,:]
            Kcc+=self.tau*b[:,None]*b[None,:]
            tsc+=self.tau*a[:,None]*db[None,:]
            tcc+=self.tau*b[:,None]*db[None,:]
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
        REdiag=np.matmul(R,self.Ediag)
        for degree in [2,4,6]:
            j=degree-1
            a=self.cs[j]*self.strace[j]
            b=cc[j]*ctrace[j]
            residual=P@b-self.Target@a
            mult=4*self.tau*(degree//2)*cc[j]*(P.T@residual)
            direction=np.mean((cvar**(degree//2-1))[:,:,None]*REdiag,axis=0)
            g+=mult[:,None]*direction
        g=(g-R*np.sum(g*R,axis=1,keepdims=True))/zn/self.const
        gt=(-2*np.sum(cross*tsc,axis=0)+2*np.sum(gram*tcc,axis=0))/self.const
        if detail:
            decoded=self.invout@P if hasattr(self,"invout") else P/self.outscale[:,None]
            return loss,R,t,decoded,Kcc
        return loss,np.r_[g.ravel(),gt]
