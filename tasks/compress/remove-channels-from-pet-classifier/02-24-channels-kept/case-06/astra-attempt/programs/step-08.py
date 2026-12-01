# WHY: Extend tensor factorization to globally averaged, shifted kernels with exact padding structure.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.linalg import solve
from weight_compress import TensorCompression,coeff,gram_from_coeff,N

class PooledTensorCompression(TensorCompression):
    def __init__(self):
        super().__init__()
        geometry=np.load('/work/pooling_geometry.npz')
        E=geometry['embed']; dp=geometry['dpos']
        F5=self.D['conv5_w'].astype(float).reshape(128,-1)
        Q5=F5/np.linalg.norm(F5,axis=1,keepdims=True)
        g5=np.abs(self.D['bn5_gamma'].astype(float))
        u5,*_=coeff(self.D['bn5_beta']/g5)
        C5=gram_from_coeff(np.clip(Q5@Q5.T,-1,1),u5*g5[:,None])
        C5=C5/np.mean(np.diag(C5))
        channel=.2*np.eye(128)+.8*C5
        raw_components=[]
        for S in self.S:
            raw_components.append((S[None,:,None,:],np.zeros((1,128))))
        for spatial in (np.eye(8),geometry['spatial']):
            G=np.einsum('rict,cd,tu,sjdu->risj',E,channel,spatial,E,optimize=True)
            diag=np.stack([np.diag(G[r,:,r,:]) for r in range(8)])
            target=self.gamma**2-np.mean(dp*dp,axis=0)
            assert np.all(target>0)
            scale=np.sqrt(target/diag.mean(axis=0))
            G*=scale[None,:,None,None]*scale[None,None,None,:]
            raw_components.append((G,dp.copy()))
        self.components=[]
        constants=[]
        AA=self.A.T@self.P@self.A
        for G,dp in raw_components:
            R=len(dp); flat=G.reshape(R*128,R*128)
            sigma=np.sqrt(np.diag(flat))
            mu=(dp+self.beta[None,:]).ravel()
            us,_,ms,_,_=coeff(mu/sigma)
            ds=us*sigma[:,None]
            corr=np.clip(flat/sigma[:,None]/sigma[None,:],-1,1)
            Kss=gram_from_coeff(corr,ds).reshape(R,128,R,128).mean(axis=(0,2))
            ms=(sigma*ms).reshape(R,128).mean(axis=0)
            const=np.sum(AA*Kss)
            self.components.append(dict(G=G,dp=dp,R=R,sigma=sigma,us=us,ds=ds,Kss=Kss,ms=ms))
            constants.append(const)
        nominal=np.array([.125,.25,.125,.25,.25])
        weights=nominal/np.array(constants)
        self.weights=weights/weights.sum()
        self.ms=sum(w*c['ms'] for w,c in zip(self.weights,self.components))
        self.Kss=np.zeros((128,128))
        for w,c in zip(self.weights,self.components):
            dm=c['ms']-self.ms
            self.Kss+=w*(c['Kss']+np.outer(dm,dm))
        self.constant=np.sum(AA*self.Kss)
        self.component_constants=constants

    def evaluate(self,x,gradient=True,details=False):
        C,beta,V,norms=self.decode(x)
        Kcc=np.zeros((24,24)); Kcs=np.zeros((24,128))
        caches=[]; means=[]
        for comp in self.components:
            G=comp['G']; dp=comp['dp']; R=comp['R']
            CS=np.einsum('ja,rasb->rjsb',C,G,optimize=True)
            cov4=np.einsum('rjsb,kb->rjsk',CS,C,optimize=True)
            cov=cov4.reshape(R*24,R*24)
            cross=CS.reshape(R*24,R*128)
            sig=np.sqrt(np.maximum(np.diag(cov),1e-16))
            mu=(dp@C.T+beta[None,:]).ravel()
            t=mu/sig
            a,da,m,phi,Phi=coeff(t)
            dc=a*sig[:,None]
            Rcc=np.clip(cov/sig[:,None]/sig[None,:],-1,1)
            Rcs=np.clip(cross/sig[:,None]/comp['sigma'][None,:],-1,1)
            pcc=np.ones_like(Rcc); pcs=np.ones_like(Rcs)
            kc=np.zeros_like(Rcc); ks=np.zeros_like(Rcs)
            kc_cov=np.zeros_like(Rcc); ks_cov=np.zeros_like(Rcs)
            kc_sig=np.zeros_like(Rcc); ks_sig=np.zeros_like(Rcs)
            kc_b=np.zeros_like(Rcc); ks_b=np.zeros_like(Rcs)
            for j in range(N):
                n=j+1
                kc_cov+=n*np.outer(a[:,j],a[:,j])*pcc
                ks_cov+=n*np.outer(a[:,j],comp['us'][:,j])*pcs
                pcc*=Rcc; pcs*=Rcs
                kc+=np.outer(dc[:,j],dc[:,j])*pcc
                ks+=np.outer(dc[:,j],comp['ds'][:,j])*pcs
                z=(1-n)*a[:,j]-t*da[:,j]
                kc_sig+=np.outer(z,dc[:,j])*pcc
                ks_sig+=np.outer(z,comp['ds'][:,j])*pcs
                kc_b+=np.outer(da[:,j],dc[:,j])*pcc
                ks_b+=np.outer(da[:,j],comp['ds'][:,j])*pcs
            mean=(sig*m).reshape(R,24).mean(axis=0)
            means.append(mean)
            caches.append((CS,sig,kc,ks,kc_cov,ks_cov,kc_sig,ks_sig,kc_b,ks_b,phi,Phi))
        mean=sum(w*m for w,m in zip(self.weights,means))
        for w,comp,m,cache in zip(self.weights,self.components,means,caches):
            R=comp['R']; kc,ks=cache[2:4]
            dm=m-mean; ds=comp['ms']-self.ms
            Kcc+=w*(kc.reshape(R,24,R,24).mean(axis=(0,2))+np.outer(dm,dm))
            Kcs+=w*(ks.reshape(R,24,R,128).mean(axis=(0,2))+np.outer(dm,ds))
        Kcc+=self.ridge*np.eye(24)
        B=solve(Kcc,Kcs@self.A.T,assume_a='pos').T
        H=B.T@self.P@B
        J=B.T@self.P@self.A
        loss=self.constant-np.sum(J*Kcs)
        if details:
            return dict(loss=loss/self.constant,C=C,beta=beta,B=B,mean=mean,
                        const=self.constant,condition=np.linalg.cond(Kcc),
                        coeff_norm=np.linalg.norm(C),fc_norm=np.linalg.norm(B))
        gradC=np.zeros_like(C); gradb=np.zeros_like(beta)
        for w,comp,m,cache in zip(self.weights,self.components,means,caches):
            G=comp['G']; dp=comp['dp']; R=comp['R']
            CS,sig,kc,ks,kc_cov,ks_cov,kc_sig,ks_sig,kc_b,ks_b,phi,Phi=cache
            HH=np.tile(H,(R,R))/(R*R)
            JJ=np.tile(J,(R,R))/(R*R)
            gcc=(HH*kc_cov).reshape(R,24,R,24)
            gcs=(-2*JJ*ks_cov).reshape(R,24,R,128)
            gC=2*np.einsum('rjsk,skrl->jl',gcc,CS,optimize=True)
            gC+=np.einsum('rjsi,rlsi->jl',gcs,G,optimize=True)
            gs=2*np.sum(HH*kc_sig,axis=1)-2*np.sum(JJ*ks_sig,axis=1)
            gb=2*np.sum(HH*kc_b,axis=1)-2*np.sum(JJ*ks_b,axis=1)
            gm=2*(H@(m-mean)-J@(comp['ms']-self.ms))
            gs+=(gm[None,:]*phi.reshape(R,24)/R).ravel()
            gb+=(gm[None,:]*Phi.reshape(R,24)/R).ravel()
            CSdiag=np.stack([CS[r,:,r,:] for r in range(R)])
            gC+=np.einsum('rj,rjl->jl',(gs/sig).reshape(R,24),CSdiag,optimize=True)
            gb=gb.reshape(R,24)
            gC+=gb.T@dp
            gradC+=w*gC
            gradb+=w*gb.sum(axis=0)
        gradV=gradC@self.invX.T
        gradraw=(gradV-np.sum(gradV*V,axis=1,keepdims=True)*V)/norms
        grad=np.concatenate([gradraw.ravel(),gradb])/self.constant
        self.calls+=1
        return loss/self.constant,grad
'''
open('/work/pooled_compress.py','w').write(code)
import sys,time,numpy as np
sys.path.insert(0,'/work')
from pooled_compress import PooledTensorCompression
start=time.time()
M=PooledTensorCompression()
x=np.load('/work/tensor_cluster_1.npy')
value,gradient=M.evaluate(x)
print('component weight-tensor energies',M.component_constants)
print('normalized component weights',M.weights)
print('combined objective before refinement',value,'seconds',time.time()-start)
rng=np.random.default_rng(345)
for j in range(3):
    direction=rng.standard_normal(x.size); direction/=np.linalg.norm(direction)
    h=1e-5
    numerical=(M.evaluate(x+h*direction)[0]-M.evaluate(x-h*direction)[0])/(2*h)
    analytic=gradient@direction
    print('pooled gradient check',j,numerical,analytic,abs(numerical-analytic))
