# WHY: Implement pooled-convolution weight-tensor matching and validate its gradients.
# Spatial arrays contain embedded filters, never network activations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from decompose import WeightDecomposition

def coeffs(sig,beta,degree):
    t=beta/sig
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    h=[ndtr(t)];dh=[phi]
    for p in range(2,degree+1):
        fac=np.sqrt(factorial(p))
        h.append(phi*eval_hermitenorm(p-2,-t)/fac)
        dh.append(phi*eval_hermitenorm(p-1,-t)/fac)
    h=np.stack(h,axis=1);dh=np.stack(dh,axis=1)
    a=sig[:,None,:]*h
    ds=h-t[:,None,:]*dh
    db=dh
    mean=sig*phi+beta*ndtr(t)
    return a,ds,db,mean,phi,ndtr(t)

class Geometry:
    def __init__(self,C,Cross,Coord,D,delta,t,degree):
        self.C=C;self.Cross=Cross;self.Coord=Coord;self.D=D
        self.L=len(C);self.degree=degree
        self.Tdiag=np.array([Coord[r,r] for r in range(self.L)])
        self.ss=np.sqrt(np.array([np.diag(C[r,r]) for r in range(self.L)]))
        self.src=coeffs(self.ss,t[None,:]+delta,degree)[0]
        self.mus=coeffs(self.ss,t[None,:]+delta,degree)[3].mean(axis=0)
        rho=C/(self.ss[:,None,:,None]*self.ss[None,:,None,:])
        power=np.ones_like(rho)
        self.Kss=np.zeros((128,128))
        for p in range(degree):
            power*=rho
            self.Kss+=np.mean(self.src[:,None,p,:,None]*self.src[None,:,p,None,:]*power,axis=(0,1))
    def forward(self,U,t):
        sig=np.sqrt(np.maximum(np.einsum("ka,rab,kb->rk",U,self.Tdiag,U,optimize=True),1e-16))
        beta=t[None,:]+self.D@U.T
        ac,ds,db,mu,phi,Phi=coeffs(sig,beta,self.degree)
        covsu=np.einsum("rsid,jd->rsij",self.Cross,U,optimize=True)
        covuu=np.einsum("ia,rsab,jb->rsij",U,self.Coord,U,optimize=True)
        rsu=covsu/(self.ss[:,None,:,None]*sig[None,:,None,:])
        ruu=covuu/(sig[:,None,:,None]*sig[None,:,None,:])
        psu=np.ones_like(rsu);puu=np.ones_like(ruu)
        Ksu=np.zeros((128,28));Kuu=np.zeros((28,28))
        for p in range(self.degree):
            psu*=rsu;puu*=ruu
            Ksu+=np.mean(self.src[:,None,p,:,None]*ac[None,:,p,None,:]*psu,axis=(0,1))
            Kuu+=np.mean(ac[:,None,p,:,None]*ac[None,:,p,None,:]*puu,axis=(0,1))
        cache=(sig,ac,ds,db,phi,Phi,rsu,ruu)
        return Ksu,Kuu,mu.mean(axis=0),cache
    def backward(self,U,cache,cross,same,dmu):
        sig,ac,ds,db,phi,Phi,rsu,ruu=cache
        psu=np.ones_like(rsu);puu=np.ones_like(ruu)
        gsu=np.zeros_like(rsu);guu=np.zeros_like(ruu)
        gac=np.zeros_like(ac)
        f=1/(self.L*self.L)
        for p in range(self.degree):
            gsu+=(p+1)*f*cross[None,None,:,:]*self.src[:,None,p,:,None]*ac[None,:,p,None,:]*psu
            guu+=(p+1)*f*same[None,None,:,:]*ac[:,None,p,:,None]*ac[None,:,p,None,:]*puu
            psu*=rsu;puu*=ruu
            esu=f*cross[None,None,:,:]*psu
            euu=f*same[None,None,:,:]*puu
            gac[:,p,:]+=np.einsum("rsij,ri->sj",esu,self.src[:,p,:],optimize=True)
            gac[:,p,:]+=np.einsum("rsij,sj->ri",euu,ac[:,p,:],optimize=True)
            gac[:,p,:]+=np.einsum("rsij,ri->sj",euu,ac[:,p,:],optimize=True)
        gs=-np.sum(gsu*rsu,axis=(0,2))/sig
        gs-=np.sum(guu*ruu,axis=(1,3))/sig
        gs-=np.sum(guu*ruu,axis=(0,2))/sig
        gs+=np.sum(gac*ds,axis=1)+dmu[None,:]*phi/self.L
        gb=np.sum(gac*db,axis=1)+dmu[None,:]*Phi/self.L
        gsu/=self.ss[:,None,:,None]*sig[None,:,None,:]
        guu/=sig[:,None,:,None]*sig[None,:,None,:]
        gu=np.einsum("rsij,rsid->jd",gsu,self.Cross,optimize=True)
        gu+=np.einsum("rsij,jb,rsab->ia",guu,U,self.Coord,optimize=True)
        gu+=np.einsum("rsij,ia,rsab->jb",guu,U,self.Coord,optimize=True)
        gu+=np.einsum("rk,ka,rab->kb",gs/sig,U,self.Tdiag,optimize=True)
        gu+=gb.T@self.D
        return gu,gb.sum(axis=0)

class SpatialDecomposition:
    def __init__(self,degree=20,local_fraction=.25,ridge=1e-5):
        self.base=WeightDecomposition(degree=degree)
        b=self.base
        self.F=b.F*b.gamma[None,:]
        self.H=b.H
        self.G=self.F.T@self.H@self.F
        self.ridge=ridge
        x=b.X
        local=Geometry((x@x.T)[None,None,:,:],x[None,None,:,:],
                       np.eye(128)[None,None,:,:],np.zeros((1,128)),
                       np.zeros((1,128)),b.t,degree)
        geo=np.load("/work/spatial_geometry.npz")
        pooled=Geometry(geo["C"],geo["Cross"],geo["Coord"],geo["D"],geo["delta"],b.t,degree)
        self.models=[local,pooled]
        energies=np.array([np.sum(self.G*m.Kss) for m in self.models])
        weights=np.array([local_fraction,1-local_fraction])/energies
        self.weights=weights/weights.sum()
        self.energies=energies
        self.mus=np.array([m.mus for m in self.models])
        self.ms=np.sum(self.weights[:,None]*self.mus,axis=0)
        self.Kss=sum(a*m.Kss for a,m in zip(self.weights,self.models))
        for a,ms in zip(self.weights,self.mus):
            self.Kss+=a*np.outer(ms-self.ms,ms-self.ms)
        self.total=np.sum(self.G*self.Kss)
    def evaluate(self,z,details=False):
        Q=z[:3584].reshape(28,128)
        n=np.linalg.norm(Q,axis=1)
        U=Q/n[:,None];t=z[3584:]
        results=[m.forward(U,t) for m in self.models]
        mus=np.array([r[2] for r in results])
        mc=np.sum(self.weights[:,None]*mus,axis=0)
        Ksu=sum(a*r[0] for a,r in zip(self.weights,results))
        Kuu=sum(a*r[1] for a,r in zip(self.weights,results))
        for a,ms,mu in zip(self.weights,self.mus,mus):
            Ksu+=a*np.outer(ms-self.ms,mu-mc)
            Kuu+=a*np.outer(mu-mc,mu-mc)
        Kuu=(Kuu+Kuu.T)/2
        V=cho_solve(cho_factor(Kuu+self.ridge*np.eye(28),lower=True),(self.F@Ksu).T).T
        loss=self.total-np.sum(V*(self.H@self.F@Ksu))
        cross=-2*(self.F.T@self.H@V)
        same=V.T@self.H@V
        if details:
            errors=[]
            for m,r in zip(self.models,results):
                errors.append(np.sum(self.G*m.Kss)+np.sum(cross*r[0])+np.sum(same*r[1]))
            return loss,U,t,V,mc,np.array(errors)
        gu=np.zeros_like(U);gt=np.zeros_like(t)
        for a,m,r,ms,mu in zip(self.weights,self.models,results,self.mus,mus):
            dmu=a*(cross.T@(ms-self.ms)+2*same@(mu-mc))
            du,dt=m.backward(U,r[3],a*cross,a*same,dmu)
            gu+=du;gt+=dt
        gq=(gu-np.sum(gu*U,axis=1)[:,None]*U)/n[:,None]
        return loss,np.r_[gq.ravel(),gt]
    def save(self,z,path):
        loss,U,t,V,mc,errors=self.evaluate(z,True)
        b=self.base
        bias=b.w["fc1_b"].astype(float)+self.F@self.ms-V@mc
        np.savez(path,conv6_w=(U@b.physical).reshape(28,128,7,1),
                 conv6_b=U@b.center+t,fc1_w=V,fc1_b=bias)
        return loss,errors
'''
open("/work/spatial_decompose.py","w").write(code)
import sys
sys.path.insert(0,"/work")
exec(code)
import time
z=np.load("/work/free_cluster1_z.npy")
m=SpatialDecomposition()
start=time.time()
f,g=m.evaluate(z)
print("Geometry energies:",m.energies,"mixture weights:",m.weights)
print("Initial spatial objective:",f,"evaluation seconds",time.time()-start)
rng=np.random.default_rng(12)
for j in range(3):
    d=rng.normal(size=z.size);d/=np.linalg.norm(d)
    eps=1e-5
    fd=(m.evaluate(z+eps*d,True)[0]-m.evaluate(z-eps*d,True)[0])/(2*eps)
    print("Spatial tensor gradient check",j,fd,g@d)
print("Initial geometry errors:",m.evaluate(z,True)[-1])
np.savez("/work/spatial_config.npz",degree=np.array(20),local_fraction=np.array(.25))
