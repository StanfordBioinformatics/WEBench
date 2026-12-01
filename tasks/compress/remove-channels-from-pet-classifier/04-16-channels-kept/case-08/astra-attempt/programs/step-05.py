# WHY: Implement a weight-only coupled tensor decomposition; no input examples or network evaluations are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import minimize
from math import factorial

def coeff(t, degrees):
    t=np.asarray(t)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    vals=[]; deriv=[]
    for n in degrees:
        if n==1:
            vals.append(ndtr(t)); deriv.append(phi)
        else:
            vals.append(phi*eval_hermitenorm(n-2,-t)/np.sqrt(float(factorial(n))))
            deriv.append(phi*eval_hermitenorm(n-1,-t)/np.sqrt(float(factorial(n))))
    return np.asarray(vals),np.asarray(deriv)

class Factorizer:
    def __init__(self, A, b, F, c, H, gamma, beta, degrees=tuple(range(1,11)), ridge=1e-4):
        self.A=A; self.b=b; self.F=F; self.c=c
        self.gamma=gamma; self.beta=beta
        self.degrees=degrees; self.ridge=ridge
        U,s,Vt=np.linalg.svd(A,full_matrices=False)
        X=U*s
        r=np.median((gamma/np.linalg.norm(A,axis=1))**2)
        gram=X@X.T
        lam=np.linalg.solve(gram**2,gamma**2-r*np.diag(gram))
        cov=r*np.eye(len(gamma))+X.T@(lam[:,None]*X)
        ev,evc=eigh(cov)
        if ev.min()<=0:
            raise ValueError("The weight-space metric must be positive definite")
        root=(evc*np.sqrt(ev))@evc.T
        invroot=(evc*(1/np.sqrt(ev)))@evc.T
        Z=X@root
        self.Q=Z/gamma[:,None]
        self.mapconv=invroot@Vt
        self.mapbias=np.linalg.solve(Z,b-beta)
        metric=H.T@H+np.diag(np.sum(H*H,axis=0))
        metric/=np.trace(metric)/len(metric)
        self.outroot=np.linalg.cholesky(metric).T
        self.Fw=self.outroot@F
        sc,_=coeff(beta/gamma,degrees)
        self.D=np.asarray([self.Fw*(gamma*sn)[None,:] for sn in sc])
        self.Dun=np.asarray([F*(gamma*sn)[None,:] for sn in sc])
        G=self.Q@self.Q.T
        self.constants=np.array([np.sum((dn.T@dn)*(G**n)) for n,dn in zip(degrees,self.D)])
        self.constant=self.constants.sum()

    def unpack(self,x):
        raw=x[:16*self.Q.shape[1]].reshape(16,-1)
        norms=np.linalg.norm(raw,axis=1)
        V=raw/norms[:,None]
        return raw,norms,V,x[16*self.Q.shape[1]:]

    def evaluate(self,x,grad=True):
        raw,norms,V,t=self.unpack(x)
        co,dc=coeff(t,self.degrees)
        S=self.Q@V.T
        R=V@V.T
        K=self.ridge*np.eye(16)
        Y=np.zeros((self.F.shape[0],16))
        yn=[]; rp=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            rr=R**n; yy=dn@(S**n)
            rp.append(rr); yn.append(yy)
            K+=np.outer(co[j],co[j])*rr
            Y+=yy*co[j][None,:]
        C=np.linalg.solve(K,Y.T).T
        loss=self.constant-np.sum(C*Y)
        if not grad:
            return loss,V,t,co,S,R,K,C
        Z=C.T@C
        gV=np.zeros_like(V); gt=np.zeros(16)
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            dS=-2*n*(dn.T@C)*co[j][None,:]*(S**(n-1))
            dR=n*Z*np.outer(co[j],co[j])*(R**(n-1))
            gV+=dS.T@self.Q+2*dR@V
            gt+=2*dc[j]*((Z*rp[j])@co[j]-np.sum(C*yn[j],axis=0))
        graw=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norms[:,None]
        return float(loss),np.concatenate([graw.ravel(),gt])

    def components(self,x):
        loss,V,t,co,S,R,K,Cw=self.evaluate(x,False)
        Y=sum((dn@(S**n))*co[j][None,:] for j,(n,dn) in enumerate(zip(self.degrees,self.Dun)))
        C=np.linalg.solve(K,Y.T).T
        residuals=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            cn=Cw*co[j][None,:]
            residuals.append(self.constants[j]+np.sum((cn.T@cn)*(R**n))
                             -2*np.sum((dn.T@cn)*(S**n)))
        return loss,V,t,C,np.asarray(residuals)

    def arrays(self,x):
        loss,V,t,C,residuals=self.components(x)
        msrc=self.gamma*np.exp(-.5*(self.beta/self.gamma)**2)/np.sqrt(2*np.pi)+self.beta*ndtr(self.beta/self.gamma)
        mnew=np.exp(-.5*t*t)/np.sqrt(2*np.pi)+t*ndtr(t)
        return dict(conv6_w=(V@self.mapconv).reshape(16,128,7,1),
                    conv6_b=V@self.mapbias+t,fc1_w=C,fc1_b=self.c+self.F@msrc-C@mnew)

    def initial(self,seed,kind="cluster"):
        rng=np.random.default_rng(seed)
        q=self.Q
        importance=np.sum(self.Fw*self.Fw,axis=0)*self.gamma**2
        if kind=="cluster":
            choices=[rng.choice(len(q),p=importance/importance.sum())]
            for j in range(1,16):
                dist=np.maximum(1-np.max(q@q[choices].T,axis=1),0)
                p=importance*dist**2
                choices.append(rng.choice(len(q),p=p/p.sum()))
            V=q[choices].copy()
            for j in range(100):
                labels=np.argmax(q@V.T,axis=1)
                nv=V.copy()
                for k in range(16):
                    mask=labels==k
                    if mask.any():
                        v=np.sum(q[mask]*importance[mask,None],axis=0)
                        nv[k]=v/np.linalg.norm(v)
                if np.linalg.norm(nv-V)<1e-9: break
                V=nv
            t=np.full(16,np.median(self.beta/self.gamma))
        elif kind=="linear":
            _,_,vh=np.linalg.svd(self.D[0]@q,full_matrices=False)
            rot,_=np.linalg.qr(rng.standard_normal((16,16)))
            V=rot@vh[:16]
            t=np.full(16,1.5)
        elif kind=="paired":
            _,_,vh=np.linalg.svd(self.D[0]@q,full_matrices=False)
            V=np.concatenate([vh[:8],-vh[:8]],axis=0)
            V+=.01*rng.standard_normal(V.shape)
            V/=np.linalg.norm(V,axis=1,keepdims=True)
            t=np.full(16,.15)
        return np.concatenate([V.ravel(),t])

def load_factorizer():
    z=np.load("/work/weights_analysis.npz")
    s=np.load("/work/weight_geometry.npz")
    return Factorizer(z["A"],z["b"],z["F"],z["c"],z["H"],s["gamma"],s["beta"])
'''
open("/work/tensor_compress.py","w").write(code)
import sys
sys.path.insert(0,"/work")
from tensor_compress import load_factorizer
import numpy as np
f=load_factorizer()
x=f.initial(0)
val,g=f.evaluate(x)
rng=np.random.default_rng(11)
direction=rng.standard_normal(x.shape)
direction/=np.linalg.norm(direction)
eps=1e-5
fd=(f.evaluate(x+eps*direction,False)[0]-f.evaluate(x-eps*direction,False)[0])/(2*eps)
print("Tensor objective:",val,"total tensor norm squared:",f.constant)
print("Gradient directional check:",g@direction,fd)
print("Source tensor norms by degree:",f.constants)
np.savez("/work/tensor_initial.npz",x=x)
