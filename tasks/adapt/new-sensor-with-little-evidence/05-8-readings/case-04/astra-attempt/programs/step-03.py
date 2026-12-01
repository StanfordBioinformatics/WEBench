# WHY: Integrate a bounded sensor-calibration model using only source and deployment moments, without evaluating any network.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.special import logsumexp

class Calibration:
    def __init__(self):
        D=np.load("/work/source_arrays.npz")
        H=np.load("/work/moment_stats.npz")
        self.order=H["planes"].ravel()
        self.mu=D["mu"][self.order]
        self.m=H["mean"][self.order]
        self.C=H["C"][np.ix_(self.order,self.order)]
        self.Q=np.linalg.inv(self.C)
        self.S=H["S"][np.ix_(self.order,self.order)]
        self.n=int(H["n"])
        E=np.zeros((12,12,12))
        for b in range(6):
            ix=slice(2*b,2*b+2)
            E[2*b,ix,ix]=np.eye(2)
            E[2*b+1,ix,ix]=np.array([[0,1],[-1,0]])
        self.K=np.array([[np.trace(self.Q@E[i]@self.S@E[j].T)
                          for j in range(12)] for i in range(12)])
        self.K=(self.K+self.K.T)/2
        self.lo=np.array([-4*np.pi/9,-.4,-1.5,-1.5])
        self.hi=-self.lo

    def transform(self,p):
        a=np.exp(-p[:,:,1])*np.cos(p[:,:,0])
        b=np.exp(-p[:,:,1])*np.sin(p[:,:,0])
        t=np.stack([a,b],axis=-1).reshape(-1,12)
        v=self.m.reshape(1,6,2)-p[:,:,2:]
        r=np.stack([a*v[:,:,0]+b*v[:,:,1],-b*v[:,:,0]+a*v[:,:,1]],axis=-1).reshape(-1,12)-self.mu
        return t,r

    def energy(self,p):
        t,r=self.transform(p)
        return (2*self.n*p[:,:,1].sum(1)
                +.5*(self.n-1)*np.sum((t@self.K)*t,axis=1)
                +.5*self.n*np.sum((r@self.Q)*r,axis=1))

    def rejuvenate(self,p,energy,temp,rng,sweeps,scale=1.05):
        N=len(p)
        t,r=self.transform(p)
        chols=[]
        for k in range(6):
            cov=np.cov(p[:,k,:],rowvar=False)
            cov+=np.diag((self.hi-self.lo)**2)*1e-8
            chols.append(np.linalg.cholesky(cov)*scale)
        accepted=np.zeros(6)
        for _ in range(sweeps):
            for k in rng.permutation(6):
                sl=slice(2*k,2*k+2)
                old=p[:,k,:]
                proposal=old+rng.standard_normal((N,4))@chols[k].T
                valid=np.all((proposal>=self.lo)&(proposal<=self.hi),axis=1)
                a=np.exp(-proposal[:,1])*np.cos(proposal[:,0])
                b=np.exp(-proposal[:,1])*np.sin(proposal[:,0])
                tp=np.stack([a,b],axis=1)
                v=self.m[sl]-proposal[:,2:]
                rp=np.stack([a*v[:,0]+b*v[:,1],-b*v[:,0]+a*v[:,1]],axis=1)-self.mu[sl]
                dt=tp-t[:,sl]; dr=rp-r[:,sl]
                change=(2*self.n*(proposal[:,1]-old[:,1])
                        +(self.n-1)*np.sum(dt*(t@self.K[:,sl]),axis=1)
                        +.5*(self.n-1)*np.sum((dt@self.K[sl,sl])*dt,axis=1)
                        +self.n*np.sum(dr*(r@self.Q[:,sl]),axis=1)
                        +.5*self.n*np.sum((dr@self.Q[sl,sl])*dr,axis=1))
                acc=valid&(np.log(rng.random(N))<-temp*change)
                p[acc,k,:]=proposal[acc]
                t[acc,sl]=tp[acc]; r[acc,sl]=rp[acc]
                energy[acc]+=change[acc]
                accepted[k]+=acc.mean()
        # Recompute to eliminate accumulated floating-point error.
        energy=self.energy(p)
        return p,energy,accepted/sweeps

    def sample(self,N=8192,seed=1,sweeps=18,final_sweeps=80):
        rng=np.random.default_rng(seed)
        p=rng.uniform(self.lo,self.hi,size=(N,6,4))
        energy=self.energy(p)
        temp=0.; stage=0; history=[]
        while temp<1-1e-12:
            def weights(delta):
                lw=-delta*energy
                lw-=logsumexp(lw)
                w=np.exp(lw)
                return w,1/np.sum(w*w)
            w,ess=weights(1-temp)
            if ess<.78*N:
                lo,hi=0.,1-temp
                for _ in range(36):
                    mid=(lo+hi)/2
                    wm,em=weights(mid)
                    if em<.78*N: hi=mid
                    else: lo=mid
                delta=lo; w,ess=weights(delta)
            else: delta=1-temp
            temp=min(1.,temp+delta)
            positions=(rng.random()+np.arange(N))/N
            ids=np.searchsorted(np.cumsum(w),positions)
            p=p[ids].copy(); energy=energy[ids].copy()
            p,energy,acc=self.rejuvenate(p,energy,temp,rng,sweeps)
            stage+=1
            history.append([temp,energy.mean(),*acc])
            print("stage",stage,"temperature",round(temp,5),
                  "energy",round(energy.mean(),3),"accept",np.round(acc,3),flush=True)
        p,energy,acc=self.rejuvenate(p,energy,1.,rng,final_sweeps)
        return p,energy,np.array(history)
'''
open("/work/calibration.py","w").write(code)
import sys
sys.path.insert(0,"/work")
from calibration import Calibration
M=Calibration()
p,e,h=M.sample(N=8192,seed=36147,sweeps=18,final_sweeps=80)
np.savez("/work/posterior_pilot.npz",parameters=p,energy=e,history=h,order=M.order)
print("Posterior means: angle(deg), log-gain, two offsets")
out=p.mean(0); out[:,0]*=180/np.pi
print(out)
print("Posterior SDs (same units)")
out=p.std(0); out[:,0]*=180/np.pi
print(out)
print("Angle 5/50/95 percentiles, degrees")
print(np.percentile(p[:,:,0],[5,50,95],axis=0)*180/np.pi)
print("Gain 5/50/95 percentiles")
print(np.exp(np.percentile(p[:,:,1],[5,50,95],axis=0)))
