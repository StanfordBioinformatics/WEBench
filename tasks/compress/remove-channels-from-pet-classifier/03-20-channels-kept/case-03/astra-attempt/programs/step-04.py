# WHY: Implement a weight-only tensor decomposition objective and verify its analytic gradient.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

def coefficients(t, orders=8):
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.empty((orders,len(t))); dc=np.empty_like(c)
    c[0]=ndtr(t); dc[0]=phi
    for n in range(2,orders+1):
        c[n-1]=phi*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n))
        dc[n-1]=phi*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n))
    return c,dc

class WeightTensorCompression:
    def __init__(self, R, H, metric, tsource, k=20, evenweight=.5, ridge=1e-4):
        self.R=R; self.H=H; self.k=k; self.ridge=ridge
        ev,U=np.linalg.eigh(R)
        self.X=U*np.sqrt(np.maximum(ev,1e-10))[None,:]
        self.Xinv=(U/np.sqrt(np.maximum(ev,1e-10))[None,:]).T
        self.d=self.X.shape[1]
        em,Um=np.linalg.eigh(metric)
        self.L=(Um*np.sqrt(np.maximum(em,0))[None,:]).T@H
        self.ac,_=coefficients(tsource)
        self.orders=len(self.ac)
        self.weights=np.r_[1.,np.full(self.orders-1,evenweight)]
        K=np.zeros_like(R)
        for n in range(1,self.orders+1):
            K+=self.weights[n-1]*np.outer(self.ac[n-1],self.ac[n-1])*R**n
        self.Ktt=K
        self.constant=np.sum((self.L.T@self.L)*K)
    def unpack(self,z):
        raw=z[:self.k*self.d].reshape(self.k,self.d)
        norm=np.sqrt(np.sum(raw*raw,axis=1,keepdims=True)+1e-30)
        return raw/norm,z[self.k*self.d:],norm
    def evaluate(self,z,gradient=True,detail=False):
        V,t,norm=self.unpack(z)
        cs,dcs=coefficients(t,self.orders)
        P=self.X@V.T; S=V@V.T
        Kts=np.zeros_like(P); Kss=np.zeros_like(S)
        dP=np.zeros_like(P); dS=np.zeros_like(S)
        dtP=np.zeros_like(P); dtS=np.zeros_like(S)
        for n in range(1,self.orders+1):
            w=self.weights[n-1]; a=self.ac[n-1]; c=cs[n-1]; dc=dcs[n-1]
            ac=np.outer(a,c); cc=np.outer(c,c)
            Kts+=w*ac*P**n
            Kss+=w*cc*S**n
            dP+=w*n*ac*P**(n-1)
            dS+=w*n*cc*S**(n-1)
            dtP+=w*np.outer(a,dc)*P**n
            dtS+=w*np.outer(dc,c)*S**n
        factor=cho_factor(Kss+self.ridge*np.eye(self.k),lower=True,check_finite=False)
        C=self.L@Kts
        B=cho_solve(factor,C.T,check_finite=False).T
        val=self.constant-np.sum(C*B)
        if detail:
            Bout=cho_solve(factor,(self.H@Kts).T,check_finite=False).T
            return dict(V=V,t=t,Pmix=V@self.Xinv,B=Bout,
                        objective=val/self.constant,Kts=Kts,Kss=Kss)
        gp=-2*(self.L.T@B)
        gs=B.T@B
        gv=(gp*dP).T@self.X+2*(gs*dS)@V
        gt=np.sum(gp*dtP,axis=0)+2*np.sum(gs*dtS,axis=1)
        gv=(gv-np.sum(gv*V,axis=1,keepdims=True)*V)/norm
        grad=np.r_[gv.ravel(),gt]/self.constant
        return val/self.constant,grad
    def seed(self,seed):
        rng=np.random.default_rng(seed)
        importance=np.sum(self.L*self.L,axis=0)
        centers=[int(rng.choice(len(self.X),p=importance/importance.sum()))]
        for j in range(1,self.k):
            dist=1-np.max(self.X@self.X[centers].T,axis=1)
            p=importance*np.maximum(dist,0)**2
            p[centers]=0
            centers.append(int(rng.choice(len(p),p=p/p.sum())))
        V=self.X[centers].copy()
        for step in range(80):
            assign=np.argmax(self.X@V.T,axis=1)
            old=V.copy()
            for j in range(self.k):
                m=assign==j
                if m.any():
                    V[j]=np.sum(self.X[m]*importance[m,None],axis=0)
                    V[j]/=np.linalg.norm(V[j])
            if np.max(np.abs(V-old))<1e-9: break
        return np.r_[V.ravel(),np.full(self.k,.05)]
    def optimize(self,z,maxiter=800):
        bounds=[(None,None)]*(self.k*self.d)+[(-.65,2.)]*self.k
        return minimize(self.evaluate,z,jac=True,method="L-BFGS-B",bounds=bounds,
                        options=dict(maxiter=maxiter,ftol=2e-12,gtol=3e-7,maxcor=25,maxls=40))
'''
Path("/work/tensor_compress.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_compress import WeightTensorCompression
W=np.load("/work/weights.npz"); G=np.load("/work/geometry.npz")
# A regularized weight metric: ordinary filter geometry plus conv5-derived geometry.
R=.35*G["euclidean"]+.65*G["conv5_rho0.5"]
F=np.asarray(W["fc1_w"],float)
P=np.asarray(W["fc2_w"],float); P-=P.mean(0)
M=P.T@P; M/=np.trace(M)/128
M=.5*np.eye(128)+.25*M+.25*np.diag(np.diag(M))
H=F*G["gamma"][None,:]
t=G["beta"]/G["gamma"]
np.savez("/work/objective.npz",R=R,H=H,M=M,t=t)
obj=WeightTensorCompression(R,H,M,t)
z=obj.seed(0)
val,grad=obj.evaluate(z)
rng=np.random.default_rng(123)
for j in range(4):
    direction=rng.normal(size=z.shape); direction/=np.linalg.norm(direction)
    eps=2e-5
    numeric=(obj.evaluate(z+eps*direction)[0]-obj.evaluate(z-eps*direction)[0])/(2*eps)
    exact=grad@direction
    print("gradient check",j,"numeric",numeric,"analytic",exact,"difference",numeric-exact)
print("Initial relative weight-tensor objective",val)
np.save("/work/start.npy",z)
