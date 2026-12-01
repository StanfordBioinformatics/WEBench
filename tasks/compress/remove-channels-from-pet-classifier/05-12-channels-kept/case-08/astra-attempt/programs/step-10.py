# WHY: Implement and differentiate the pooled weight-tensor factorization; finite differences test only this algebraic objective.
from pathlib import Path
import sys,numpy as np
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import solve
from factorize import coefficients
D=np.load('/work/pooled_data.npz')
R=D['blocks']; X=D['Xavg']; IX=np.linalg.inv(X)
delta=D['delta']; means=D['means']; std=D['std']
V=D['V']; H=D['H']
RD=np.stack([R[r,r] for r in range(8)])

def scaled_coeff(mu,var,order):
    sig=np.sqrt(np.maximum(var,1e-12))
    a=mu/sig
    c,d=coefficients(a,order)
    aa=[];dm=[];dv=[]
    for n in range(1,order+1):
        aa.append(sig**(1-n)*c[n-1])
        dm.append(sig**(-n)*d[n-1])
        dv.append(.5*sig**(-1-n)*((1-n)*c[n-1]-a*d[n-1]))
    return np.asarray(aa),np.asarray(dm),np.asarray(dv)

class PooledFactor:
    def __init__(self,order=8,ridge=1e-4,local_share=0.):
        self.order=order;self.ridge=ridge
        # local_share optionally preserves a per-position coefficient-tensor component.
        self.pairweight=np.full((8,8),(1-local_share)/64)
        self.pairweight+=local_share*np.eye(8)/8
        self.cs,_,_=scaled_coeff(means,std**2,order)
        G=V.T@H@V
        self.parts=[]
        for n,cs in enumerate(self.cs,1):
            K=np.einsum('ri,sk,rsik,rs->ik',cs,cs,R**n,self.pairweight,optimize=True)
            self.parts.append(np.sum(G*K))
        self.const=sum(self.parts)
        self.calls=0
    def calc(self,z,gradient=True,details=False):
        raw=z[:1536].reshape(12,128)
        lengths=np.linalg.norm(raw,axis=1)
        B=raw/lengths[:,None]
        T=B@IX
        theta=z[1536:]
        P=np.matmul(R,T.T)
        S=np.einsum('ai,rsib->rsab',T,P,optimize=True)
        var=np.stack([np.diag(S[r,r]) for r in range(8)])
        mu=delta@T.T+theta
        ct,dm,dv=scaled_coeff(mu,var,self.order)
        Kxy=np.zeros((128,12))
        Kbb=self.ridge*np.eye(12)
        gp=np.zeros_like(P)
        gs=np.zeros_like(S)
        for n,(cs,cc) in enumerate(zip(self.cs,ct),1):
            xy=np.einsum('ri,sj->rsij',cs,cc)
            bb=np.einsum('ri,sj->rsij',cc,cc)
            Kxy+=np.einsum('rsij,rs->ij',xy*P**n,self.pairweight)
            Kbb+=np.einsum('rsij,rs->ij',bb*S**n,self.pairweight)
            gp+=n*xy*P**(n-1)
            gs+=n*bb*S**(n-1)
        cross=V@Kxy
        Q=solve(Kbb,cross.T,assume_a='pos').T
        HQ=H@Q
        loss=self.const-np.sum(Q*(H@cross))
        Z=Q.T@HQ
        L=V.T@HQ
        if details:
            errors=[]
            for n,(cs,cc) in enumerate(zip(self.cs,ct),1):
                kxy=np.einsum('ri,sj,rsij,rs->ij',cs,cc,P**n,self.pairweight,optimize=True)
                kbb=np.einsum('ri,sj,rsij,rs->ij',cc,cc,S**n,self.pairweight,optimize=True)
                errors.append(self.parts[n-1]-2*np.sum(L*kxy)+np.sum(Z*kbb))
            sig=np.sqrt(var);a=mu/sig
            c0=(sig*np.exp(-a*a/2)/np.sqrt(2*np.pi)+mu*ndtr(a)).mean(axis=0)
            return dict(B=B,T=T,theta=theta,Q=Q,loss=loss,errors=np.array(errors),
                        c0=c0,ridge_loss=self.ridge*np.sum(Q*HQ))
        if not gradient:
            return loss
        gp*=(-2*L)[None,None,:,:]*self.pairweight[:,:,None,None]
        gs*=Z[None,None,:,:]*self.pairweight[:,:,None,None]
        gT=np.einsum('rsij,rsik->jk',gp,R,optimize=True)
        gT+=2*np.einsum('rsab,rsib->ai',gs,P,optimize=True)
        gc=[]
        for n,(cs,cc) in enumerate(zip(self.cs,ct),1):
            v=-2*np.einsum('ij,ri,rsij,rs->sj',L,cs,P**n,self.pairweight,optimize=True)
            v+=2*np.einsum('jl,sl,rsjl,rs->rj',Z,cc,S**n,self.pairweight,optimize=True)
            gc.append(v)
        gc=np.asarray(gc)
        gmu=np.sum(gc*dm,axis=0)
        gv=np.sum(gc*dv,axis=0)
        gT+=gmu.T@delta
        gT+=2*np.einsum('rj,ji,rik->jk',gv,T,RD,optimize=True)
        gtheta=gmu.sum(axis=0)
        gB=gT@IX.T
        graw=(gB-B*np.sum(gB*B,axis=1,keepdims=True))/lengths[:,None]
        self.calls+=1
        return loss,np.r_[graw.ravel(),gtheta]
'''
Path('/work/pooled_factor.py').write_text(code)
sys.path.insert(0,'/work')
from pooled_factor import PooledFactor,X
D=np.load('/work/factor_data.npz')
best=np.load('/work/factor_best.npz')
Told=best['B']@np.linalg.inv(D['X'])
B=Told@X
lengths=np.linalg.norm(B,axis=1)
B/=lengths[:,None]
z=np.r_[B.ravel(),best['theta']/lengths]
obj=PooledFactor(order=8,ridge=1e-4,local_share=.1)
loss,g=obj.calc(z)
rng=np.random.default_rng(7)
for idx in list(rng.choice(1536,6,replace=False))+[1536,1541,1547]:
    dz=np.zeros_like(z);dz[idx]=1e-5
    fd=(obj.calc(z+dz,False)-obj.calc(z-dz,False))/(2e-5)
    print("gradient",idx,g[idx],fd,"error",abs(fd-g[idx]))
print("source pooled tensor squared norms",obj.parts)
print("initial pooled loss",loss,"relative",loss/obj.const)
print("initial residuals",obj.calc(z,details=True)['errors'])
np.save('/work/pooled_initial.npy',z)
