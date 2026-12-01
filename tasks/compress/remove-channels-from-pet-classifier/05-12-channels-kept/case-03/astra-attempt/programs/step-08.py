# WHY: Implement and verify derivatives for the joint weight-tensor factorization.
# The optimization variables are weight factors; no network is run.
import numpy as np
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
class TensorObjective:
    def __init__(self,data,regularization=0.001):
        self.d=data
        self.regularization=regularization
        self.calls=0
        self.cscale=4.0
    def pack(self,C,U,t):
        return np.r_[C.ravel()/self.cscale,U.ravel(),t]
    def unpack(self,x):
        C=x[:1536].reshape(128,12)*self.cscale
        raw=x[1536:3072].reshape(12,128)
        lens=np.linalg.norm(raw,axis=1)
        U=raw/lens[:,None]
        return C,U,x[3072:],raw,lens
    def __call__(self,x,details=False):
        d=self.d
        C,U,t,raw,lens=self.unpack(x)
        E=d["M"]-C@U
        EJ=E@d["J"]
        linear=np.sum(EJ*E)
        gC=-2*EJ@U.T
        gU=-2*C.T@EJ
        gt=np.zeros(12)
        value=linear+self.regularization*np.sum(C*C)
        gC+=2*self.regularization*C
        Ksc=d["Lblocks"]@U.T
        UR=np.einsum("ia,bac->bic",U,d["Rblocks"],optimize=True)
        Kcc=UR@U.T
        Wcc=C.T@C
        pp=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        qq=ndtr(t)
        terms=[]
        for n,Dn in zip(d["orders"],d["Ds"]):
            n=int(n)
            a=pp*eval_hermitenorm(n-2,-t)/(np.sqrt(factorial(n))*qq)
            da=pp*eval_hermitenorm(n-1,-t)/(np.sqrt(factorial(n))*qq)-a*pp/qq
            Ks=Ksc**n
            Kc=Kcc**n
            Ksavg=Ks.mean(axis=0)
            Kcavg=Kc.mean(axis=0)
            Wsc=Dn.T@C
            AA=np.outer(a,a)
            cand=np.sum(Wcc*AA*Kcavg)
            cross=np.sum(Wsc*a[None,:]*Ksavg)
            term=cand-2*cross
            terms.append(term)
            value+=term
            gC+=2*C@(AA*Kcavg)-2*Dn@(Ksavg*a[None,:])
            Qc=(n/64)*(Wcc*AA)[None,:,:]*(Kcc**(n-1))
            # Sum over row pairs; transpose pairing supplies the second term.
            gU+=2*np.einsum("bij,bja->ia",Qc,
                            np.einsum("ja,bca->bjc",U,d["Rblocks"],optimize=True),
                            optimize=True)
            Qs=(-2*n/64)*(Wsc*a[None,:])[None,:,:]*(Ksc**(n-1))
            gU+=np.einsum("bij,bia->ja",Qs,d["Lblocks"],optimize=True)
            gt+=2*((Wcc*Kcavg)@a-np.sum(Wsc*Ksavg,axis=0))*da
        graw=(gU-np.sum(gU*U,axis=1,keepdims=True)*U)/lens[:,None]
        grad=np.r_[gC.ravel()*self.cscale,graw.ravel(),gt]
        self.calls+=1
        if details:
            return dict(value=value,linear=linear,terms=np.array(terms),
                        reg=self.regularization*np.sum(C*C))
        return value,grad
'''
Path("/work/tensor_objective.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_objective import TensorObjective
d=dict(np.load("/work/joint_tensor_data.npz"))
obj=TensorObjective(d)
x=obj.pack(d["C0"],d["U0"],d["t0"])
val,grad=obj(x)
print("initial decomposition",obj(x,details=True))
rng=np.random.default_rng(73)
for k in range(5):
    direction=rng.normal(size=x.size)
    direction/=np.linalg.norm(direction)
    eps=2e-5
    fd=(obj(x+eps*direction)[0]-obj(x-eps*direction)[0])/(2*eps)
    an=grad@direction
    print("derivative check",k,"finite difference",fd,"analytic",an,"difference",fd-an)
np.save("/work/joint_tensor_initial.npy",x)
