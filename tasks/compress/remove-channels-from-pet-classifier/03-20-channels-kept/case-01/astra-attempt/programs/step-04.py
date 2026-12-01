# WHY: Implement and gradient-check a joint factorization of weight tensors, not a fit to network behavior.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
threadpool_limits(limits=2)

def coefficients(t,N):
    t=np.asarray(t)
    p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.empty((N+2,len(t)))
    c[0]=p+t*ndtr(t)
    c[1]=ndtr(t)
    for n in range(2,N+2):
        c[n]=(-1.)**(n-2)*eval_hermitenorm(n-2,t)*p/np.sqrt(factorial(n))
    deriv=np.empty((N+1,len(t)))
    deriv[0]=ndtr(t)
    for n in range(1,N+1):
        deriv[n]=np.sqrt(n+1)*c[n+1]
    return c[:N+1],deriv

class Factorizer:
    def __init__(self,R,G,t,H,N=12,ridge=1e-4,output_weight=.5):
        self.N=N
        self.ridge=ridge
        self.G=G
        self.R=R
        vals,E=np.linalg.eigh(R)
        order=np.argsort(vals)[::-1]
        vals,E=vals[order],E[:,order]
        self.U=E*np.sqrt(np.maximum(vals,1e-12))[None,:]
        self.cs,_=coefficients(t,N)
        H=H-H.mean(axis=0,keepdims=True)
        HH=H.T@H
        self.Q=output_weight*HH+(1-output_weight)*np.diag(np.diag(HH))
        self.Q*=len(HH)/np.trace(self.Q)
        self.C=G.T@self.Q@G
        self.Kss=np.zeros_like(R)
        for n in range(1,N+1):
            self.Kss+=np.outer(self.cs[n],self.cs[n])*R**n
        self.constant=np.sum(self.C*self.Kss)

    def unpack(self,x):
        Vraw=x[:-20].reshape(20,128)
        norms=np.linalg.norm(Vraw,axis=1,keepdims=True)
        V=Vraw/norms
        return V,x[-20:],norms

    def calculate(self,x,details=False):
        V,t,norms=self.unpack(x)
        cc,dc=coefficients(t,self.N)
        X=self.U@V.T
        Y=V@V.T
        Ksc=np.zeros_like(X)
        Kcc=np.zeros_like(Y)
        Kx=np.zeros_like(X)
        Ky=np.zeros_like(Y)
        Kt_sc=np.zeros_like(X)
        Kt_cc=np.zeros_like(Y)
        xp=np.ones_like(X)
        yp=np.ones_like(Y)
        for n in range(1,self.N+1):
            o=np.outer(self.cs[n],cc[n])
            p=np.outer(cc[n],cc[n])
            Kx+=n*o*xp
            Ky+=n*p*yp
            xp=xp*X
            yp=yp*Y
            Ksc+=o*xp
            Kcc+=p*yp
            Kt_sc+=np.outer(self.cs[n],dc[n])*xp
            Kt_cc+=np.outer(dc[n],cc[n])*yp
        Kcc.flat[::21]+=self.ridge
        chol=cho_factor(Kcc,lower=True,check_finite=False)
        T=cho_solve(chol,Ksc.T,check_finite=False).T
        D=self.G@T
        B=self.C@T
        M=T.T@self.C@T
        loss=self.constant-np.sum(B*Ksc)
        dV=(-2*B*Kx).T@self.U+2*(M*Ky)@V
        dt=-2*np.sum(B*Kt_sc,axis=0)+2*np.sum(M*Kt_cc,axis=1)
        dV=(dV-V*np.sum(dV*V,axis=1,keepdims=True))/norms
        grad=np.r_[dV.ravel(),dt]/self.constant
        if details:
            return dict(loss=loss/self.constant,V=V,t=t,D=D,
                        tensor_loss=loss-self.ridge*np.trace(M),
                        ridge_loss=self.ridge*np.trace(M))
        return loss/self.constant,grad

    def optimize(self,x,maxiter=800):
        return minimize(self.calculate,x,jac=True,method='L-BFGS-B',
            bounds=[(None,None)]*(20*128)+[(-2.,8.)]*20,
            options=dict(maxiter=maxiter,ftol=1e-12,gtol=1e-7,maxcor=25,maxls=40))

    def initialize(self,kind,seed=0):
        rng=np.random.default_rng(seed)
        if kind.startswith('cluster'):
            weights=np.diag(self.C).copy()
            selected=[int(np.argmax(weights))] if seed==0 else [int(rng.choice(128,p=weights/weights.sum()))]
            distance=np.full(128,np.inf)
            for j in range(1,20):
                distance=np.minimum(distance,2-2*self.R[:,selected[-1]])
                prob=np.maximum(distance,0)*weights
                selected.append(int(rng.choice(128,p=prob/prob.sum())))
            V=self.U[selected].copy()
            for _ in range(60):
                labels=np.argmax(self.U@V.T,axis=1)
                Vnew=V.copy()
                for j in range(20):
                    ind=np.where(labels==j)[0]
                    if len(ind):
                        v=np.sum(self.U[ind]*weights[ind,None],axis=0)
                        Vnew[j]=v/np.linalg.norm(v)
                if np.max(np.abs(Vnew-V))<1e-10:
                    break
                V=Vnew
            t=np.full(20,-.2)
        else:
            vals,E=np.linalg.eigh(self.Q)
            Qsqrt=(E*np.sqrt(np.maximum(vals,0))[None,:])@E.T
            L=Qsqrt@(self.G*self.cs[1][None,:])@self.U
            _,_,vh=np.linalg.svd(L,full_matrices=False)
            if kind=='signed':
                V=np.r_[vh[:10],-vh[:10]]
                t=np.full(20,-.2)
            elif kind.startswith('mixed'):
                nlin=int(kind[5:])
                V=np.r_[vh[:nlin],self.U[rng.choice(128,20-nlin,replace=False)]]
                t=np.r_[np.full(nlin,8.),np.full(20-nlin,-.2)]
            else:
                V=vh[:20]
                t=np.full(20,.3)
        return np.r_[V.ravel(),t]
'''
Path('/work/factorize.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from factorize import Factorizer
import numpy as np
P=np.load('/work/tensor_geometry.npz')
D=np.load('/work/folded.npz')
R=.25*P['R_raw']+.75*P['R_upstream_smooth']
np.save('/work/chosen_metric.npy',R)
fac=Factorizer(R,P['G'],P['t6'],D['H'])
x=fac.initialize('cluster',0)
f,g=fac.calculate(x)
rng=np.random.default_rng(5)
print('source weighted tensor norm squared',fac.constant)
print('initial relative objective',f)
for j in range(4):
    v=rng.normal(size=x.size); v/=np.linalg.norm(v)
    eps=1e-5
    numerical=(fac.calculate(x+eps*v)[0]-fac.calculate(x-eps*v)[0])/(2*eps)
    analytic=g@v
    print('directional derivative',analytic,numerical,'difference',analytic-numerical)
result=fac.optimize(x,maxiter=500)
out=fac.calculate(result.x,details=True)
print('optimization',result.message,'iterations',result.nit,'objective',out['loss'])
print('thresholds',np.round(out['t'],3))
print('outgoing weight norms',np.round(np.linalg.norm(out['D'],axis=0),3))
np.savez('/work/factor_run0.npz',x=result.x,**out)
