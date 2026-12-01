# WHY: Implement pooling-aware weight-tensor factorization, with no evaluation on any input image.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from factorize import coefficients, Factorizer

class SpatialFactorizer:
    def __init__(self,R,delta,Rbase,hn,G,t,H,N=12,ridge=1e-4):
        self.R=R
        self.delta=delta
        self.hn=hn
        self.G=G
        self.N=N
        self.ridge=ridge
        self.local=Factorizer(Rbase,G,t,H,N=N,ridge=ridge)
        self.U=self.local.U
        self.invU=np.linalg.inv(self.U)
        self.Q=self.local.Q
        self.CGG=G.T@self.Q@G
        self.ss=np.sqrt(np.array([np.diag(R[p,p]) for p in range(8)]))
        self.ms=t[None,:]+delta
        self.ts=self.ms/self.ss
        self.cs,_=coefficients(self.ts.ravel(),N)
        self.cs=self.cs.reshape(N+1,8,128)
        self.asrc=self.cs*self.ss[None,:,:]
        self.source_mean=self.asrc[0].mean(axis=0)
        RS=R/(self.ss[:,None,:,None]*self.ss[None,:,None,:])
        self.Kss=np.zeros((128,128))
        self.source_degrees=[]
        for n in range(1,N+1):
            term=(self.asrc[n][:,None,:,None]*self.asrc[n][None,:,None,:]
                  *RS**n).sum(axis=(0,1))*hn[n]/64
            self.Kss+=term
            self.source_degrees.append(float(np.sum(self.CGG*term)))
        self.constant=float(np.sum(self.CGG*self.Kss))

    def unpack(self,x):
        vr=x[:-20].reshape(20,128)
        norm=np.linalg.norm(vr,axis=1,keepdims=True)
        V=vr/norm
        return V@self.invU,x[-20:],V,norm

    def pack(self,C,t):
        V=C@self.U
        norm=np.linalg.norm(V,axis=1)
        return np.r_[V.ravel(),t/norm]

    def calculate(self,x,details=False):
        C,t,V,norm=self.unpack(x)
        XR=self.R@C.T
        YR=C[None,None,:,:]@XR
        sc=np.sqrt(np.maximum(np.array([np.diag(YR[p,p]) for p in range(8)]),1e-14))
        mc=self.delta@C.T+t[None,:]
        tc=mc/sc
        cc,dc=coefficients(tc.ravel(),self.N)
        cc=cc.reshape(self.N+1,8,20)
        dc=dc.reshape(self.N+1,8,20)
        ac=cc*sc[None,:,:]
        X=XR/(self.ss[:,None,:,None]*sc[None,:,None,:])
        Y=YR/(sc[:,None,:,None]*sc[None,:,None,:])
        Ksc=np.zeros((128,20)); Kcc=np.zeros((20,20))
        Jxs=np.zeros_like(X); Jms=np.zeros_like(X); Jvs=np.zeros_like(X)
        Jyc=np.zeros_like(Y); Jmc=np.zeros_like(Y); Jvc=np.zeros_like(Y)
        xp=np.ones_like(X); yp=np.ones_like(Y)
        for n in range(1,self.N+1):
            w=self.hn[n]/64
            Jxs+=w*n*self.cs[n][:,None,:,None]*cc[n][None,:,None,:]*xp
            Jyc+=w*n*cc[n][:,None,:,None]*cc[n][None,:,None,:]*yp
            xp=xp*X; yp=yp*Y
            Ksc+=(w*self.asrc[n][:,None,:,None]*ac[n][None,:,None,:]*xp).sum(axis=(0,1))
            Kcc+=(w*ac[n][:,None,:,None]*ac[n][None,:,None,:]*yp).sum(axis=(0,1))
            Jms+=w*self.asrc[n][:,None,:,None]*dc[n][None,:,None,:]*xp
            vv=((1-n)*cc[n]-tc*dc[n])/(2*sc)
            Jvs+=w*self.asrc[n][:,None,:,None]*vv[None,:,None,:]*xp
            Jmc+=w*dc[n][:,None,:,None]*ac[n][None,:,None,:]*yp
            Jvc+=w*vv[:,None,:,None]*ac[n][None,:,None,:]*yp
        Kcc=(Kcc+Kcc.T)/2
        Kcc.flat[::21]+=self.ridge
        chol=cho_factor(Kcc,lower=True,check_finite=False)
        T=cho_solve(chol,Ksc.T,check_finite=False).T
        D=self.G@T
        B=self.CGG@T
        M=T.T@self.CGG@T
        loss=self.constant-np.sum(B*Ksc)
        Lxs=-2*B[None,None,:,:]*Jxs
        Lyc=M[None,None,:,:]*Jyc
        dC=(Lxs.swapaxes(-1,-2)@self.R).sum(axis=(0,1))
        dC+=2*(Lyc@XR.swapaxes(-1,-2)).sum(axis=(0,1))
        dm=(-2*B[None,None,:,:]*Jms).sum(axis=(0,2))
        dv=(-2*B[None,None,:,:]*Jvs).sum(axis=(0,2))
        dm+=2*(M[None,None,:,:]*Jmc).sum(axis=(1,3))
        dv+=2*(M[None,None,:,:]*Jvc).sum(axis=(1,3))
        dC+=dm.T@self.delta
        for p in range(8):
            dC+=2*(dv[p,:,None]*C)@self.R[p,p]
        dt=dm.sum(axis=0)
        dV=dC@self.invU.T
        dV=(dV-V*np.sum(dV*V,axis=1,keepdims=True))/norm
        grad=np.r_[dV.ravel(),dt]/self.constant
        if details:
            return dict(loss=loss/self.constant,C=C,t=t,D=D,
                        candidate_mean=ac[0].mean(axis=0),
                        tensor_loss=loss-self.ridge*np.trace(M),
                        ridge_loss=self.ridge*np.trace(M))
        return loss/self.constant,grad

    def optimize(self,x,maxiter=500):
        return minimize(self.calculate,x,jac=True,method='L-BFGS-B',
            bounds=[(None,None)]*(20*128)+[(-2.,8.)]*20,
            options=dict(maxiter=maxiter,ftol=1e-11,gtol=2e-7,maxcor=25,maxls=35))
'''
Path('/work/spatial_factorize.py').write_text(code)
import sys,time
sys.path.insert(0,'/work')
from spatial_factorize import SpatialFactorizer
from factorize import Factorizer
import numpy as np
P=np.load('/work/tensor_geometry.npz'); S=np.load('/work/folded.npz')
J=np.load('/work/spatial_geometry.npz')
fac=SpatialFactorizer(J['R'],J['delta'],J['Rbase'],J['hn'],P['G'],P['t6'],S['H'])
oldfac=Factorizer(np.load('/work/chosen_metric.npy'),P['G'],P['t6'],S['H'])
old=np.load('/work/factor_best.npz')
C0=np.linalg.solve(oldfac.U.T,old['V'].T).T
x=fac.pack(C0,old['t'])
f,g=fac.calculate(x)
print('source pooled tensor norms',np.round(fac.source_degrees,5))
print('initial pooled relative objective',f)
rng=np.random.default_rng(19)
for j in range(4):
    v=rng.normal(size=x.size); v/=np.linalg.norm(v)
    eps=1e-5
    numerical=(fac.calculate(x+eps*v)[0]-fac.calculate(x-eps*v)[0])/(2*eps)
    print('gradient check',float(g@v),numerical,'error',float(g@v-numerical))
start=time.time()
res=fac.optimize(x,maxiter=450)
out=fac.calculate(res.x,details=True)
np.savez('/work/spatial_run0.npz',x=res.x,**out)
print('optimization',res.message,'iterations',res.nit,'seconds',time.time()-start)
print('relative objective',out['loss'])
print('thresholds',np.round(out['t'],3))
print('coefficient-map row norms',np.round(np.linalg.norm(out['C'],axis=1),3))
