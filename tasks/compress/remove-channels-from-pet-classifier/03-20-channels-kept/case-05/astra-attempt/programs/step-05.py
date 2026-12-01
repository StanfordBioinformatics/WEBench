# WHY: Implement and verify a weight-only symmetric-tensor factorization objective.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

class TensorCompressor:
    def __init__(self, order=16):
        self.V=np.load("/work/weights.npz")
        self.M=np.load("/work/metric.npz")
        self.D=self.M["D"]
        self.Dinv=self.M["Dinv"]
        self.F=self.V["fc1_w"].astype(float)
        self.N=order
        self.fact=factorial(np.arange(order+1))
        self.coeff=self.M["coeff"][:order+1]
        self.T=[self.F*self.coeff[n][None,:] for n in range(order+1)]
        self.R=self.D@self.D.T
        self.const=sum(self.fact[n]*np.sum((self.T[n].T@self.T[n])*(self.R**n))
                       for n in range(1,order+1))
        self.ridge=1e-5

    def scalar_coeff(self,t):
        p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        q=ndtr(t)
        c=np.zeros((self.N+1,len(t))); dc=np.zeros_like(c)
        c[0]=p+t*q; dc[0]=q
        c[1]=q; dc[1]=p
        for n in range(2,self.N+1):
            c[n]=p*eval_hermitenorm(n-2,-t)/self.fact[n]
            dc[n]=p*eval_hermitenorm(n-1,-t)/self.fact[n]
        var=(1+t*t)*q+t*p-c[0]**2
        dvar=2*c[0]*(1-q)
        tail=var-np.sum(self.fact[1:,None]*c[1:]**2,axis=0)
        dtail=dvar-np.sum(2*self.fact[1:,None]*c[1:]*dc[1:],axis=0)
        return c,dc,tail,dtail

    def unpack(self,x):
        Er=x[:2560].reshape(20,128)
        norms=np.linalg.norm(Er,axis=1)
        E=Er/norms[:,None]
        return E,x[2560:],norms

    def objective(self,x,detail=False):
        E,t,norms=self.unpack(x)
        c,dc,tail,dtail=self.scalar_coeff(t)
        S=E@E.T
        C=self.D@E.T
        K=np.diag(tail+self.ridge)
        H=np.zeros((128,20))
        for n in range(1,self.N+1):
            K+=self.fact[n]*np.outer(c[n],c[n])*(S**n)
            H+=self.fact[n]*(self.T[n]@(C**n))*c[n][None,:]
        B=cho_solve(cho_factor(K,lower=True),H.T).T
        loss=self.const-np.sum(B*H)
        BB=B.T@B
        gS=np.zeros((20,20)); gC=np.zeros((128,20)); gt=np.diag(BB)*dtail
        pieces=[]
        for n in range(1,self.N+1):
            TB=self.T[n].T@B
            w=self.fact[n]
            gS+=w*n*BB*np.outer(c[n],c[n])*(S**(n-1))
            gC-=2*w*n*TB*c[n][None,:]*(C**(n-1))
            gt+=2*w*dc[n]*((BB*(S**n))@c[n]-np.sum(TB*(C**n),axis=0))
            if detail:
                target=w*np.sum((self.T[n].T@self.T[n])*(self.R**n))
                student=w*np.sum(BB*np.outer(c[n],c[n])*(S**n))
                cross=2*w*np.sum(TB*c[n][None,:]*(C**n))
                pieces.append(target+student-cross)
        gE=2*gS@E+gC.T@self.D
        gEr=(gE-np.sum(gE*E,axis=1,keepdims=True)*E)/norms[:,None]
        grad=np.r_[gEr.ravel(),gt]
        if detail:
            return loss,grad,B,E,t,np.array(pieces),tail
        return loss,grad

    def save(self,x,path):
        loss,grad,B,E,t,pieces,tail=self.objective(x,True)
        Rcomb=E@self.Dinv
        sd=np.sqrt(self.V["bn6_var"].astype(float)+1e-5)
        Astd=self.V["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
        bstd=(self.V["conv6_b"]-self.V["bn6_mean"]).astype(float)/sd
        c,_,_,_=self.scalar_coeff(t)
        bias=self.V["fc1_b"].astype(float)+self.F@self.coeff[0]-B@c[0]
        np.savez(path,conv6_w=(Rcomb@Astd).reshape(20,128,7,1).astype(np.float64),
                 conv6_b=(Rcomb@bstd+t).astype(np.float64),
                 fc1_w=B.astype(np.float64),fc1_b=bias.astype(np.float64))
        return loss,pieces,np.linalg.norm(B),np.linalg.norm(Rcomb@Astd)
'''
Path("/work/tensor_compressor.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_compressor import TensorCompressor
import numpy as np
tc=TensorCompressor()
_,_,vh=np.linalg.svd(tc.T[1]@tc.D,full_matrices=False)
E=np.concatenate((vh[:10],-vh[:10]))
x=np.r_[E.ravel(),np.full(20,-.1)]
f,g=tc.objective(x)
rng=np.random.default_rng(234)
for j in range(5):
    v=rng.normal(size=x.shape);v/=np.linalg.norm(v)
    eps=1e-5
    fd=(tc.objective(x+eps*v)[0]-tc.objective(x-eps*v)[0])/(2*eps)
    print("weight-objective gradient",j,"analytic",g@v,"finite difference",fd)
print("initial tensor loss",f,"target energy",tc.const)
np.save("/work/init_pair.npy",x)
