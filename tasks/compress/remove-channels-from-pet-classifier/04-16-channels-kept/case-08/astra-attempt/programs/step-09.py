# WHY: Refine the algebraic compression objective using upstream weights and exact pooling geometry.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
path="/work/tensor_compress.py"
code=open(path).read()
code=code.replace(
    'degrees=tuple(range(1,11)), ridge=1e-4):',
    'degrees=tuple(range(1,11)), ridge=1e-4, covariance=None):')
code=code.replace(
    'ev,evc=eigh(cov)',
    'if covariance is not None:\n            cov=np.asarray(covariance)\n        ev,evc=eigh(cov)')
open(path,"w").write(code)
extra=r'''
import numpy as np
from tensor_compress import Factorizer,coeff

class RefinedFactorizer(Factorizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        T=np.load("/work/weight_geometry.npz")["poolmap"]
        P=(self.mapconv.reshape(128,128,7)@T).reshape(128,-1)
        Mp=P@P.T
        linear=self.D[0]@self.Q
        ratio=np.sum((linear@Mp)*linear)/np.sum(linear*linear)
        self.M=.5*np.eye(128)+.5*Mp/ratio
        self.constants[0]=np.sum((linear@self.M)*linear)
        self.constant=self.constants.sum()

    def evaluate(self,x,grad=True):
        raw,norms,V,t=self.unpack(x)
        co,dc=coeff(t,self.degrees)
        S=self.Q@V.T; R=V@V.T
        Sl=self.Q@self.M@V.T; Rl=V@self.M@V.T
        K=self.ridge*np.eye(16); Y=np.zeros((self.F.shape[0],16))
        yn=[]; rp=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            ss=Sl if n==1 else S**n
            rr=Rl if n==1 else R**n
            yy=dn@ss
            rp.append(rr); yn.append(yy)
            K+=np.outer(co[j],co[j])*rr
            Y+=yy*co[j][None,:]
        C=np.linalg.solve(K,Y.T).T
        loss=self.constant-np.sum(C*Y)
        if not grad:
            return loss,V,t,co,S,R,K,C
        Z=C.T@C; gV=np.zeros_like(V); gt=np.zeros(16)
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            if n==1:
                dS=-2*(dn.T@C)*co[j][None,:]
                dR=Z*np.outer(co[j],co[j])
                gV+=dS.T@self.Q@self.M+2*dR@V@self.M
            else:
                dS=-2*n*(dn.T@C)*co[j][None,:]*(S**(n-1))
                dR=n*Z*np.outer(co[j],co[j])*(R**(n-1))
                gV+=dS.T@self.Q+2*dR@V
            gt+=2*dc[j]*((Z*rp[j])@co[j]-np.sum(C*yn[j],axis=0))
        graw=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norms[:,None]
        return float(loss),np.concatenate([graw.ravel(),gt])

    def components(self,x):
        loss,V,t,co,S,R,K,Cw=self.evaluate(x,False)
        Sl=self.Q@self.M@V.T; Rl=V@self.M@V.T
        Y=sum((dn@(Sl if n==1 else S**n))*co[j][None,:]
              for j,(n,dn) in enumerate(zip(self.degrees,self.Dun)))
        C=np.linalg.solve(K,Y.T).T
        residuals=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            cn=Cw*co[j][None,:]
            rr=Rl if n==1 else R**n
            ss=Sl if n==1 else S**n
            residuals.append(self.constants[j]+np.sum((cn.T@cn)*rr)-2*np.sum((dn.T@cn)*ss))
        return loss,V,t,C,np.asarray(residuals)

def load_refined():
    z=np.load("/work/weights_analysis.npz")
    s=np.load("/work/weight_geometry.npz")
    original=np.load("/work/metric_diagnostics.npz")["Cov"]
    structured=np.load("/work/structured_metric.npz")["Cov"]
    cov=.5*(original+structured)
    return RefinedFactorizer(z["A"],z["b"],z["F"],z["c"],z["H"],s["gamma"],s["beta"],
                             degrees=tuple(range(1,17)),covariance=cov)
'''
open("/work/refined_factor.py","w").write(extra)
import sys
sys.path.insert(0,"/work")
from refined_factor import load_refined
f=load_refined()
x=f.initial(10)
v,g=f.evaluate(x)
rng=np.random.default_rng(41)
d=rng.normal(size=x.shape); d/=np.linalg.norm(d)
eps=1e-5
fd=(f.evaluate(x+eps*d,False)[0]-f.evaluate(x-eps*d,False)[0])/(2*eps)
print("refined objective",v,"constant",f.constant)
print("directional gradient check",g@d,fd)
print("linear metric eigenvalues",np.quantile(np.linalg.eigvalsh(f.M),[0,.25,.5,.75,1]))
