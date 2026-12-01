# WHY: Implement pooling-aware factorization of translated weight tensors, without evaluating network inputs.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from tensor_reduce import kernel

class PoolTensor:
    def __init__(self,G,B,rh,wh,F,ridge=8e-5):
        self.nr=G.shape[0]; self.n=G.shape[2]; self.k=28
        self.G=G.reshape(-1,self.n,self.n)
        self.B=B; self.F=F; self.rh=rh; self.wh=wh
        self.ridge=ridge
        self.ir=np.repeat(np.arange(self.nr),self.nr)
        self.js=np.tile(np.arange(self.nr),self.nr)
        self.Br=B[self.ir]; self.Bs=B[self.js]
        self.Sdiag=np.stack([G[r,r]+np.outer(B[r],B[r]) for r in range(self.nr)])
        self.Ns=np.sqrt(np.diagonal(self.Sdiag,axis1=1,axis2=2))
        self.meanB=B.mean(0)
        self.Savg=self.Sdiag.mean(0)
        e,U=np.linalg.eigh(self.Savg)
        self.root=(U*np.sqrt(e)[None,:])@U.T
        self.invroot=(U/np.sqrt(e)[None,:])@U.T
        ns=self.Ns[self.ir,:,None]*self.Ns[self.js,None,:]
        bias=self.Br[:,:,None]*self.Bs[:,None,:]
        Kss=np.zeros((self.n,self.n))
        for rh,wh in zip(self.rh,self.wh):
            co=(rh*self.G+bias)/ns
            Kss+=wh*np.mean(ns*kernel(co)[0],axis=0)
        Kss-=.25*np.outer(self.meanB,self.meanB)
        self.Kss=Kss
        self.total=np.sum((F.T@F)*Kss)
        self.calls=0
    def getP(self,x):
        X=x.reshape(self.k,self.n)
        norms=np.linalg.norm(X,axis=1)
        Q=X/norms[:,None]
        return Q@self.invroot,Q,norms
    def calc(self,x,grad=True):
        P,Q,normx=self.getP(x)
        Gp=self.G@P.T
        PG=P[None,:,:]@self.G
        Gpp=PG@P.T
        PB=self.B@P.T
        nc=np.sqrt(np.maximum(np.einsum('ki,rij,kj->rk',P,self.Sdiag,P),1e-16))
        nsc=self.Ns[self.ir,:,None]*nc[self.js,None,:]
        ncc=nc[self.ir,:,None]*nc[self.js,None,:]
        bsc=self.Br[:,:,None]*PB[self.js,None,:]
        bcc=PB[self.ir,:,None]*PB[self.js,None,:]
        Ksc=np.zeros_like(nsc); Kcc=np.zeros_like(ncc)
        if grad:
            Dsc=np.zeros_like(nsc); Esc=np.zeros_like(nsc); Rsc=np.zeros_like(nsc)
            Dcc=np.zeros_like(ncc); Ecc=np.zeros_like(ncc); Rcc=np.zeros_like(ncc)
        for rh,wh in zip(self.rh,self.wh):
            ts=(rh*Gp+bsc)/nsc; tc=(rh*Gpp+bcc)/ncc
            ks,ds=kernel(ts); kc,dc=kernel(tc)
            Ksc+=wh*nsc*ks; Kcc+=wh*ncc*kc
            if grad:
                Dsc+=wh*rh*ds; Esc+=wh*ds; Rsc+=wh*(ks-ts*ds)
                Dcc+=wh*rh*dc; Ecc+=wh*dc; Rcc+=wh*(kc-tc*dc)
        mb=P@self.meanB
        Ksc=Ksc.mean(0)-.25*np.outer(self.meanB,mb)
        Kcc=Kcc.mean(0)-.25*np.outer(mb,mb)
        D=self.F@Ksc
        C=cho_solve(cho_factor(Kcc+self.ridge*np.eye(self.k),lower=True),D.T).T
        loss=self.total-np.sum(D*C)
        if not grad: return loss,P,C,nc
        gs=-2*(self.F.T@C)
        gc=C.T@C
        # Derivatives of the polynomial inner products and norm factors.
        gp=np.matmul((gs[None]*Dsc).transpose(0,2,1),self.G).sum(0)
        gb=np.einsum('rij,ri->rj',gs[None]*Esc,self.Br)
        gp+=gb.T@self.Bs
        radial=np.sum(gs[None]*Rsc*(self.Ns[self.ir,:,None]/nc[self.js,None,:]),axis=1)
        ps=P[None,:,:]@self.Sdiag[self.js]
        gp+=np.einsum('rk,rki->ki',radial,ps)
        gp+=2*np.matmul((gc[None]*Dcc).transpose(0,2,1),PG).sum(0)
        gb=np.einsum('rij,ri->rj',gc[None]*Ecc,PB[self.ir])
        gp+=2*gb.T@self.Bs
        radial=np.sum(gc[None]*Rcc*(nc[self.ir,:,None]/nc[self.js,None,:]),axis=1)
        gp+=2*np.einsum('rk,rki->ki',radial,ps)
        gp/=self.nr**2
        gp-=.25*np.outer(gs.T@self.meanB,self.meanB)
        gp-=.5*np.outer(gc@mb,self.meanB)
        gq=gp@self.invroot.T
        gx=(gq-(gq*Q).sum(1)[:,None]*Q)/normx[:,None]
        self.calls+=1
        return loss,gx.ravel()
    def optimize(self,P,maxiter=600):
        X=P@self.root
        return minimize(self.calc,X.ravel(),jac=True,method='L-BFGS-B',
            options={'maxiter':maxiter,'maxcor':25,'ftol':2e-10,'gtol':2e-6,'maxls':35})
    def export(self,x,A,b,fb,filename):
        loss,P,C,nc=self.calc(x,False)
        # Fixed algebraic correction: norm-weighted and affine weight sums.
        newfb=fb+(self.F@self.Ns.mean(0)-C@nc.mean(0))/np.sqrt(2*np.pi)
        newfb+=.5*(self.F-C@P)@self.meanB
        np.savez(filename,conv6_w=(P@A).reshape(self.k,128,7,1).astype(np.float64),
                 conv6_b=(P@b).astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=newfb.astype(np.float64))
        return P,C,newfb
'''
Path('/work/pool_tensor.py').write_text(code)
import sys, numpy as np, time
sys.path.insert(0,'/work')
from pool_tensor import PoolTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
start=time.time()
obj=PoolTensor(M['G'],M['B'],M['rh'],M['wh'],D['F'])
P=np.load('/work/tensor_solution.npz')['P']
x=(P@obj.root).ravel()
f,g=obj.calc(x)
rng=np.random.default_rng(47); v=rng.normal(size=x.shape); v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.calc(x+eps*v,False)[0]-obj.calc(x-eps*v,False)[0])/(2*eps)
print('source tensor norm',obj.total,'initial residual',f,'fraction',f/obj.total)
print('gradient check',fd,g@v,'error',abs(fd-g@v))
print('setup and gradient check seconds',time.time()-start)
