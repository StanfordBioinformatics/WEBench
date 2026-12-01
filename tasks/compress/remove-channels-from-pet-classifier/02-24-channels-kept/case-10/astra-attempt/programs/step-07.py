# WHY: Implement and gradient-check a weights-only tensor decomposition; no network evaluation occurs.
from pathlib import Path
code=r'''
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
import time

class Decomposer:
    def __init__(self, dimension=64, degree=20, ridge=1e-5):
        G=np.load('/work/tensor_geometry.npz')
        self.d=dimension
        self.m=degree
        self.ridge=ridge
        self.E=G['E'][:,:dimension]
        self.Ei=G['Ei'][:,:dimension]
        self.t0=G['t']
        self.a=G['a'][:degree]
        self.hx=G['hx'][:degree]
        self.F=G['F']
        self.H=G['H']
        self.K=G['K']
        self.total=float(np.trace(self.H@self.K@self.H.T))
        L=G['L'][:,:dimension,:dimension]
        B=G['B'][:,:,:dimension]
        self.L=np.concatenate([L,L[1:].transpose(0,2,1)],axis=0)
        # For the negative spatial lags, source/student cross-covariances transpose before projection.
        R=G['R']
        self.B=np.concatenate([B,np.array([r.T@self.Ei for r in R[1:]])],axis=0)
        self.w=np.r_[G['wy'],G['wy'][1:]]
        self.last=None
        self.calls=0

    def coeff(self,t):
        p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        a=np.array([ndtr(t)]+[
            p*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
            for m in range(2,self.m+1)])
        da=np.array([p]+[
            p*eval_hermitenorm(m-1,-t)/np.sqrt(factorial(m))
            for m in range(2,self.m+1)])
        return a,da

    def evaluate(self,z,gradient=True,details=False):
        Z=z[:24*self.d].reshape(24,self.d)
        norms=np.linalg.norm(Z,axis=1)
        U=Z/norms[:,None]
        t=z[24*self.d:]
        a,da=self.coeff(t)
        X=self.B@U.T
        UL=U@self.L
        Y=UL@U.T
        xp=np.ones_like(X)
        yp=np.ones_like(Y)
        Kts=np.zeros((128,24))
        Kss=np.zeros((24,24))
        # Store only the degree-wise pooled powers, and recompute powers for derivatives.
        px=[]; py=[]
        for m in range(self.m):
            xp=xp*X; yp=yp*Y
            P=np.einsum('l,lij->ij',self.w,xp)
            Q=np.einsum('l,lij->ij',self.w,yp)
            px.append(P); py.append(Q)
            Kts+=self.hx[m]*self.a[m,:,None]*a[m,None,:]*P
            Kss+=self.hx[m]*np.outer(a[m],a[m])*Q
        Kss=(Kss+Kss.T)/2
        reg=Kss+self.ridge*np.eye(24)
        Hcross=self.H@Kts
        D=np.linalg.solve(reg,Hcross.T).T
        explained=float(np.sum(D*Hcross))
        loss=self.total-explained
        if details:
            Fnew=np.linalg.solve(reg,(self.F@Kts).T).T
            return dict(U=U,t=t,Fnew=Fnew,loss=loss,total=self.total,
                        Kss=Kss,Kts=Kts,coefficient_norm=np.linalg.norm(Fnew))
        if not gradient: return loss/self.total
        GX=-2*self.H.T@D
        GY=D.T@D
        dx=np.zeros_like(X); dy=np.zeros_like(Y)
        gt=np.zeros(24)
        xp=np.ones_like(X); yp=np.ones_like(Y)
        for m in range(self.m):
            n=m+1
            tscoef=self.hx[m]*self.a[m,:,None]*a[m,None,:]
            sscoef=self.hx[m]*np.outer(a[m],a[m])
            dx+=n*self.w[:,None,None]*xp*(GX*tscoef)[None,:,:]
            dy+=n*self.w[:,None,None]*yp*(GY*sscoef)[None,:,:]
            gt+=self.hx[m]*da[m]*np.sum(GX*px[m]*self.a[m,:,None],axis=0)
            gt+=2*self.hx[m]*da[m]*((GY*py[m])@a[m])
            xp=xp*X; yp=yp*Y
        gu=np.sum(dx.transpose(0,2,1)@self.B,axis=0)
        gu+=np.sum(dy@(U@self.L.transpose(0,2,1))+
                   dy.transpose(0,2,1)@UL,axis=0)
        gz=(gu-np.sum(gu*U,axis=1)[:,None]*U)/norms[:,None]
        grad=np.r_[gz.ravel(),gt]/self.total
        self.calls+=1
        self.last=(loss,explained,np.linalg.norm(grad))
        return loss/self.total,grad

    def cluster_init(self,seed):
        rng=np.random.default_rng(seed)
        X=self.E/np.linalg.norm(self.E,axis=1)[:,None]
        importance=np.linalg.norm(self.H,axis=0)
        selected=[int(rng.choice(128,p=importance/importance.sum()))]
        best=X@X[selected[0]]
        for j in range(1,24):
            prob=importance*np.maximum(0,1-best)**2
            prob[selected]=0
            selected.append(int(rng.choice(128,p=prob/prob.sum())))
            best=np.maximum(best,X@X[selected[-1]])
        U=X[selected].copy()
        labels=np.zeros(128,dtype=int)
        for it in range(100):
            newlabels=np.argmax(X@U.T,axis=1)
            if it>0 and np.array_equal(labels,newlabels): break
            labels=newlabels
            for j in range(24):
                members=np.flatnonzero(labels==j)
                if len(members):
                    U[j]=np.sum(X[members]*importance[members,None],axis=0)
                    U[j]/=np.linalg.norm(U[j])
        t=np.array([np.average(self.t0[labels==j],weights=importance[labels==j])
                    if np.any(labels==j) else -.15 for j in range(24)])
        return np.r_[U.ravel(),t]

def optimize(seed=0,dimension=64,degree=20,maxiter=500,start=None,tag='run'):
    obj=Decomposer(dimension,degree)
    z=obj.cluster_init(seed) if start is None else start
    initial=obj.evaluate(z,details=True)
    print(tag,'initial',initial['loss']/initial['total'],flush=True)
    st=time.time()
    count=[0]
    def callback(z):
        count[0]+=1
        if count[0]%50==0:
            print(tag,'iteration',count[0],'loss/energy',obj.last[0]/obj.total,
                  'seconds',round(time.time()-st,1),flush=True)
    bounds=[(None,None)]*(24*dimension)+[(-1.5,3.)]*24
    result=minimize(obj.evaluate,z,jac=True,method='L-BFGS-B',bounds=bounds,
                    callback=callback,options=dict(maxiter=maxiter,ftol=1e-11,gtol=2e-7,maxcor=20))
    out=obj.evaluate(result.x,details=True)
    print(tag,'done',result.message,'relative residual',out['loss']/out['total'],
          'F norm',out['coefficient_norm'],'thresholds',np.round(out['t'],3),
          'seconds',round(time.time()-st,1),flush=True)
    np.savez('/work/'+tag+'.npz',z=result.x,**out)
    return result.x,out

if __name__=='__main__':
    o=Decomposer()
    z=o.cluster_init(5)
    f,g=o.evaluate(z)
    rng=np.random.default_rng(17)
    direction=rng.standard_normal(z.size)
    direction/=np.linalg.norm(direction)
    h=1e-5
    fd=(o.evaluate(z+h*direction,gradient=False)-o.evaluate(z-h*direction,gradient=False))/(2*h)
    print('analytic directional derivative',g@direction,'finite difference',fd)
    st=time.time()
    for _ in range(5): o.evaluate(z)
    print('seconds per objective/gradient',(time.time()-st)/5,'initial relative residual',f)
'''
Path('/work/decompose.py').write_text(code)
exec(compile(code,'/work/decompose.py','exec'))
