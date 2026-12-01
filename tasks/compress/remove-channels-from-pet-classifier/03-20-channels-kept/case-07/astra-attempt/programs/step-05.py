# WHY: Implement and verify a compression objective consisting only of algebraic weight-tensor discrepancies.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

def coeff(t, degree):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    a=[ndtr(t)]
    da=[phi]
    for p in range(2,degree+1):
        den=np.sqrt(factorial(p))
        a.append(phi*eval_hermitenorm(p-2,-t)/den)
        da.append(phi*eval_hermitenorm(p-1,-t)/den)
    return np.asarray(a),np.asarray(da)

class TensorCompression:
    def __init__(self, C, F, sig, mu, Q=None, degree=12, ridge=1e-4):
        self.n=len(sig); self.k=20; self.degree=degree; self.ridge=ridge
        e,v=np.linalg.eigh(C)
        self.U=v*np.sqrt(np.maximum(e,1e-9))[None,:]
        self.invU=np.linalg.inv(self.U)
        self.C=self.U@self.U.T
        self.F=F; self.sig=sig; self.mu=mu
        self.Q=np.eye(F.shape[0]) if Q is None else Q
        self.B=F.T@self.Q@F
        self.a,_=coeff(mu/sig,degree)
        self.a=self.a*sig[None,:]
        self.Kss=np.zeros_like(C)
        self.constants=[]
        for p in range(1,degree+1):
            K=np.outer(self.a[p-1],self.a[p-1])*self.C**p
            self.Kss+=K
            self.constants.append(np.sum(self.B*K))
        self.constant=sum(self.constants)
        self.calls=0
    def unpack(self,x):
        Y=x[:self.k*self.n].reshape(self.k,self.n)
        norm=np.linalg.norm(Y,axis=1)
        V=Y/norm[:,None]
        t=x[self.k*self.n:]
        return Y,norm,V,t
    def evaluate(self,x,details=False):
        Y,norm,V,t=self.unpack(x)
        ac,dac=coeff(t,self.degree)
        H=self.U@V.T
        G=V@V.T
        Ksc=np.zeros((self.n,self.k))
        Kcc=np.zeros((self.k,self.k))
        for p in range(1,self.degree+1):
            Ksc+=np.outer(self.a[p-1],ac[p-1])*H**p
            Kcc+=np.outer(ac[p-1],ac[p-1])*G**p
        L=cho_factor(Kcc+self.ridge*np.eye(self.k),lower=True,check_finite=False)
        Z=cho_solve(L,Ksc.T,check_finite=False).T
        P=self.F@Z
        Dsc=self.B@Z
        Dcc=Z.T@Dsc
        loss=self.constant-np.sum(Ksc*Dsc)
        GH=np.zeros_like(H); GG=np.zeros_like(G); gt=np.zeros(self.k)
        errors=[]
        for p in range(1,self.degree+1):
            a=self.a[p-1]; c=ac[p-1]; dc=dac[p-1]
            Hp=H**p; Gp=G**p
            GH+=-2*p*Dsc*np.outer(a,c)*H**(p-1)
            GG+=p*Dcc*np.outer(c,c)*G**(p-1)
            gt+=-2*dc*np.sum(Dsc*a[:,None]*Hp,axis=0)
            gt+=2*dc*np.sum(Dcc*c[None,:]*Gp,axis=1)
            if details:
                errors.append(self.constants[p-1]+np.sum(Dcc*np.outer(c,c)*Gp)
                              -2*np.sum(Dsc*np.outer(a,c)*Hp))
        gV=GH.T@self.U+(GG+GG.T)@V
        gY=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norm[:,None]
        grad=np.r_[gY.ravel(),gt]
        self.calls+=1
        if details:
            return {"loss":loss,"errors":np.array(errors),"P":P,"V":V,"t":t,"R":V@self.invU,
                    "condition":np.linalg.cond(Kcc+self.ridge*np.eye(self.k))}
        return loss,grad
    def init(self,kind,seed=0):
        rng=np.random.default_rng(seed)
        T=(self.F*self.a[0])@self.U
        _,_,v=np.linalg.svd(T,full_matrices=False)
        if kind=="pairs":
            V=np.r_[v[:10],-v[:10]]
            V+=rng.normal(0,.002,V.shape)
            t=np.zeros(20)
        elif kind=="mixed":
            V=np.r_[v[:8],-v[:8],self.U[rng.choice(self.n,4,replace=False)]]
            t=np.r_[np.zeros(16),np.full(4,-.2)]
        elif kind=="clusters":
            # Spherical k-means on weight directions, not on inputs or activations.
            weights=np.sqrt(np.maximum(np.diag(self.B),1e-12))*self.sig
            selected=[int(np.argmax(weights))]
            distance=np.ones(self.n)*np.inf
            for j in range(1,20):
                distance=np.minimum(distance,1-self.U@self.U[selected[-1]])
                selected.append(int(np.argmax(weights*distance)))
            V=self.U[selected].copy()
            for iteration in range(60):
                labels=(self.U@V.T).argmax(1)
                for j in range(20):
                    ix=np.where(labels==j)[0]
                    if len(ix):
                        V[j]=(weights[ix,None]*self.U[ix]).sum(0)
                        V[j]/=np.linalg.norm(V[j])
            t=np.full(20,-.2)
        else:
            V=rng.normal(size=(20,self.n))
            t=np.full(20,.5)
        return np.r_[V.ravel(),t]
    def optimize(self,x,maxiter=400):
        bounds=[(None,None)]*(self.k*self.n)+[(-2.5,4.)]*self.k
        return minimize(self.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                        options={"maxiter":maxiter,"ftol":2e-11,"gtol":1e-6,"maxcor":20,"maxls":30})
'''
Path("/work/tensor_compression.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
import numpy as np
Z=np.load("/work/analysis_weights.npz")
M=np.load("/work/weight_metrics.npz")
D=np.load("/work/source_weights.npz")
F2=D["fc2_w"].astype(float); F2-=F2.mean(0)
Q0=F2.T@F2
Q0+=np.diag(np.diag(Q0))
Q=.5*np.eye(128)+.5*Q0/(np.trace(Q0)/128)
C=.5*M["C0"]+.5*M["C6"]
model=TensorCompression(C,Z["F"],Z["sig"],Z["mu"],Q=Q)
x=model.init("pairs")
val,grad=model.evaluate(x)
rng=np.random.default_rng(27)
direction=rng.normal(size=len(x)); direction/=np.linalg.norm(direction)
eps=1e-5
fd=(model.evaluate(x+eps*direction)[0]-model.evaluate(x-eps*direction)[0])/(2*eps)
print("Tensor objective constant:",model.constant)
print("Initial pair objective:",val)
print("Directional gradient, finite difference:",grad@direction,fd)
print("Initial per-degree tensor errors:",model.evaluate(x,True)["errors"])
np.savez("/work/tensor_design.npz",C=C,Q=Q)
