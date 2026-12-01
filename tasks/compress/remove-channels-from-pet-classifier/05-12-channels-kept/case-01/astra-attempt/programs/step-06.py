# WHY: Optimize pooled polynomial weight tensors with analytic gradients.
# Targets are explicit products of supplied weights and BN parameters, never network evaluations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from tensor_compress import coeff

class PooledTensorFactor:
    def __init__(self,Rtu,delta,D,t,d=48,P=8,pweights=None,ridge=1e-7):
        self.Rtu=Rtu; self.delta=delta; self.D=D; self.t=t
        self.P=P; self.d=d; self.ridge=ridge
        self.pweights=np.ones(P) if pweights is None else np.asarray(pweights)[:P]
        self.S=Rtu.shape[0]; S=self.S
        R=np.mean(np.array([Rtu[s,s] for s in range(S)]),axis=0)
        self.R=R
        ev,U=np.linalg.eigh(R); ix=np.argsort(ev)[::-1][:d]
        self.ev=ev[ix]; self.E=U[:,ix]
        self.U=self.E*np.sqrt(self.ev)[None,:]
        self.invU=(self.E/np.sqrt(self.ev)[None,:]).T
        self.Etu=Rtu@self.invU.T
        self.Ctu=self.invU[None,None,:,:]@self.Etu
        self.dm=delta@self.invU.T
        sig=np.sqrt(np.array([np.diag(Rtu[s,s]) for s in range(S)]))
        ms=delta+t[None,:]
        al,_=coeff((ms/sig).ravel(),P)
        al=al.reshape(P,S,-1)
        self.asp=al*np.asarray([sig**(1-p) for p in range(1,P+1)])
        self.Sp=self.asp[:,:,None,:]*D[None,None,:,:]
        self.mus=np.mean(sig*np.exp(-.5*(ms/sig)**2)/np.sqrt(2*np.pi)+ms*ndtr(ms/sig),axis=0)
        self.source_parts=np.zeros(P)
        rp=np.ones_like(Rtu)
        for p in range(P):
            rp=rp*Rtu
            for s in range(S):
                for t0 in range(S):
                    self.source_parts[p]+=np.sum((self.Sp[p,s].T@self.Sp[p,t0])*rp[s,t0])/(S*S)
        self.constant=self.source_parts@self.pweights
        self.Cpool=self.Ctu.mean((0,1))
        self.Tlinear=np.einsum("soi,stid->od",self.Sp[0],self.Etu,optimize=True)/(S*S)

    def fun(self,x,details=False):
        k=12; d=self.d; S=self.S; denom=S*S
        raw=x[:k*d].reshape(k,d)
        norms=np.linalg.norm(raw,axis=1)
        V=raw/norms[:,None]
        th=x[k*d:]
        sc=self.Etu@V.T
        cc=(V[None,None,:,:]@self.Ctu)@V.T
        var=np.array([np.diag(cc[s,s]) for s in range(S)])
        sig=np.sqrt(np.maximum(var,1e-12))
        ms=self.dm@V.T+th[None,:]
        tau=ms/sig
        al,da=coeff(tau.ravel(),self.P)
        al=al.reshape(self.P,S,k); da=da.reshape(self.P,S,k)
        cp=np.empty_like(al); dpm=np.empty_like(al); dps=np.empty_like(al)
        for pi in range(self.P):
            p=pi+1
            cp[pi]=sig**(1-p)*al[pi]
            dpm[pi]=sig**(-p)*da[pi]
            dps[pi]=sig**(-p)*((1-p)*al[pi]-tau*da[pi])
        T=np.zeros((self.D.shape[0],k)); K=np.zeros((k,k)); cache=[]
        scp=np.ones_like(sc); ccp=np.ones_like(cc)
        for pi in range(self.P):
            scp=scp*sc; ccp=ccp*cc
            cw=np.einsum("stij,tj->sij",scp,cp[pi],optimize=True)/denom
            Tp=np.einsum("soi,sij->oj",self.Sp[pi],cw,optimize=True)
            Kp=np.einsum("stij,si,tj->ij",ccp,cp[pi],cp[pi],optimize=True)/denom
            T+=self.pweights[pi]*Tp; K+=self.pweights[pi]*Kp
            cache.append((scp.copy(),ccp.copy(),Tp,Kp))
        chol=cho_factor(K+self.ridge*np.eye(k),lower=True,check_finite=False)
        C=cho_solve(chol,T.T,check_finite=False).T
        loss=self.constant-np.sum(C*T)
        CC=C.T@C
        dsc=np.zeros_like(sc); dcc=np.zeros_like(cc)
        dmean=np.zeros((S,k)); dsig=np.zeros((S,k))
        prevsc=np.ones_like(sc); prevcc=np.ones_like(cc); parts=[]
        for pi in range(self.P):
            p=pi+1; wp=self.pweights[pi]
            scp,ccp,Tp,Kp=cache[pi]
            z=self.Sp[pi].transpose(0,2,1)@C
            dsc+=(-2*wp*p/denom)*prevsc*z[:,None,:,:]*cp[pi][None,:,None,:]
            dcc+=(wp*p/denom)*prevcc*CC[None,None,:,:]*cp[pi][:,None,:,None]*cp[pi][None,:,None,:]
            dcp=(2*wp/denom)*(np.einsum("ij,stij,tj->si",CC,ccp,cp[pi],optimize=True)
                    -np.einsum("sij,stij->tj",z,scp,optimize=True))
            dmean+=dcp*dpm[pi]; dsig+=dcp*dps[pi]
            parts.append(self.source_parts[pi]+np.sum(CC*Kp)-2*np.sum(C*Tp))
            prevsc=scp; prevcc=ccp
        dV=np.einsum("stik,stid->kd",dsc,self.Etu,optimize=True)
        dV+=2*np.einsum("stkl,stdl->kd",dcc,self.Ctu@V.T,optimize=True)
        dV+=dmean.T@self.dm
        for s in range(S):
            dV+=(dsig[s]/sig[s])[:,None]*(V@self.Ctu[s,s])
        dt=dmean.sum(0)
        draw=(dV-V*np.sum(dV*V,axis=1)[:,None])/norms[:,None]
        grad=np.r_[draw.ravel(),dt]
        if details:
            muc=np.mean(sig*np.exp(-tau*tau/2)/np.sqrt(2*np.pi)+ms*ndtr(tau),axis=0)
            return loss,V,th,C,np.array(parts),muc
        return loss,grad

def pooled_arrays(obj,x,H,e,gamma,A,a,q):
    loss,V,t,C,parts,muc=obj.fun(x,True)
    C=C/q[:,None]
    L=V@obj.invU
    return dict(conv6_w=(L@H).reshape(12,128,7,1).astype(np.float64),
                conv6_b=(L@e+t).astype(np.float64),
                fc1_w=C.astype(np.float64),
                fc1_b=(a+A@(gamma*obj.mus)-C@muc).astype(np.float64))
'''
Path("/work/pooled_compress.py").write_text(code)
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_compress import TensorFactor
from pooled_compress import PooledTensorFactor,pooled_arrays
D=np.load("/work/folded.npz"); M=np.load("/work/weight_metric.npz"); G=np.load("/work/pooled_geometry.npz")
old=np.load("/work/local_factor.npz")
q=old["q"]; A=D["A"]; gam=M["gamma"]; beta=M["beta"]
delta=G["delta"]
within=np.maximum(.25,1-np.mean(delta**2,axis=0))
Rtu=G["Rtu"]*np.sqrt(within)[None,None,:,None]*np.sqrt(within)[None,None,None,:]
obj=PooledTensorFactor(Rtu,delta,q[:,None]*A*gam[None,:],beta/gam,d=48,P=8,pweights=G["pweights"])
print("Pooled source tensor energies",obj.source_parts,"weighted total",obj.constant)
print("Source scalar mean approximation min/mean/max",obj.mus.min(),obj.mus.mean(),obj.mus.max())
ev,E=np.linalg.eigh(obj.Cpool)
Cis=(E/np.sqrt(np.maximum(ev,1e-8))[None,:])@E.T
_,ss,Vt=np.linalg.svd(obj.Tlinear@Cis,full_matrices=False)
Vlin=Vt[:12]@Cis
Vlin/=np.linalg.norm(Vlin,axis=1)[:,None]
rng=np.random.default_rng(881)
x0=np.r_[Vlin.ravel(),np.full(12,1.2)]
f,g=obj.fun(x0); errs=[]
for j in rng.choice(len(x0),24,replace=False):
    xp=x0.copy(); xm=x0.copy(); xp[j]+=1e-5; xm[j]-=1e-5
    num=(obj.fun(xp)[0]-obj.fun(xm)[0])/2e-5
    errs.append(abs(num-g[j])/(1+abs(num)+abs(g[j])))
print("Gradient check discrepancy",max(errs))
print("Projected first-order singular values",ss[:15])
bounds=[(None,None)]*(12*obj.d)+[(-1.5,6.)]*12
oldobj=TensorFactor(M["R"],q[:,None]*A*gam[None,:],beta/gam,d=48,P=8)
_,Vold,told,_,_=oldobj.fun(old["x"],True)
Lold=Vold@oldobj.invU
V0=Lold@obj.U
scale=np.linalg.norm(V0,axis=1); V0/=scale[:,None]
starts=[np.r_[V0.ravel(),told/scale],x0]
for tinit in [1.,2.,3.]:
    O,_=np.linalg.qr(rng.normal(size=(12,12)))
    V=O@Vlin
    V/=np.linalg.norm(V,axis=1)[:,None]
    starts.append(np.r_[V.ravel(),np.full(12,tinit)])
best=None; records=[]
tic=time.time()
for i,x in enumerate(starts):
    x[-12:]=np.clip(x[-12:],-1.5,6.)
    res=minimize(obj.fun,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":500,"ftol":1e-10,"gtol":2e-6,"maxcor":20})
    loss,V,t,C,parts,muc=obj.fun(res.x,True)
    print("Pooled start",i,"loss",loss,"iterations",res.nit,"thresholds",np.round(t,3),
          "parts",np.round(parts,4),"seconds",round(time.time()-tic,1),flush=True)
    records.append((loss,res.x))
    if best is None or loss<best[0]:best=(loss,res.x)
res=minimize(obj.fun,best[1],jac=True,method="L-BFGS-B",bounds=bounds,
             options={"maxiter":1600,"ftol":2e-12,"gtol":2e-7,"maxcor":30})
loss,V,t,C,parts,muc=obj.fun(res.x,True)
print("Final pooled loss",loss,"thresholds",t,"parts",parts,"seconds",time.time()-tic)
np.savez("/work/pooled_factor.npz",x=res.x,q=q,d=obj.d,P=obj.P,loss=loss,parts=parts,
         starts_x=np.stack([x for loss,x in records]),starts_loss=np.array([loss for loss,x in records]))
np.savez("/work/pooled_candidate.npz",**pooled_arrays(obj,res.x,M["H"],M["e"],gam,A,D["a"],q))
