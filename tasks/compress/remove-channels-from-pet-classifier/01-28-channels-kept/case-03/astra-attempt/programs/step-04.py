# WHY: Implement and verify an algebraic weight-tensor compression objective; this code never evaluates a network.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
import time

def coeff(t, degree=12):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    a=[ndtr(t)]; da=[phi]
    for p in range(2,degree+1):
        den=np.sqrt(float(factorial(p)))
        a.append(phi*eval_hermitenorm(p-2,-t)/den)
        da.append(phi*eval_hermitenorm(p-1,-t)/den)
    return np.array(a),np.array(da)

class TensorCompression:
    def __init__(self,w,C=None,k=28,degree=12,ridge=.001):
        self.w=w; self.k=k; self.degree=degree; self.ridge=ridge
        self.gam=w['bn6_gamma']; self.bet=w['bn6_beta']
        sc=self.gam/np.sqrt(w['bn6_var']+1e-5)
        self.A=w['conv6_w'].reshape(128,-1)*sc[:,None]
        self.b=sc*(w['conv6_b']-w['bn6_mean'])+self.bet
        self.F=w['fc1_w']
        if C is None:
            X=self.A/np.linalg.norm(self.A,axis=1)[:,None]
            C=X@X.T
        ev,U=np.linalg.eigh(C)
        order=np.argsort(ev)[::-1]; ev=ev[order]; U=U[:,order]
        self.X=U*np.sqrt(np.maximum(ev,1e-8))[None,:]
        self.C=self.X@self.X.T
        self.Xinv=np.linalg.inv(self.X)
        importance=np.sum(w['fc2_w']**2,axis=0)
        self.outscale=np.sqrt(.5+.5*importance/np.mean(importance))
        self.Fg=self.F*self.gam[None,:]*self.outscale[:,None]
        self.srca,_=coeff(self.bet/self.gam,self.degree)
        self.Cp=self.srca[:,None,:]*self.Fg[None,:,:]
        self.const=sum(np.sum((cp.T@cp)*self.C**(p+1)) for p,cp in enumerate(self.Cp))
        self.evals=0

    def objective(self,z,ret=False):
        q0=z[:self.k*128].reshape(self.k,128)
        norm=np.linalg.norm(q0,axis=1)
        Q=q0/norm[:,None]
        t=z[self.k*128:]
        a,da=coeff(t,self.degree)
        G=Q@Q.T
        R=Q@self.X.T
        K=self.ridge*np.eye(self.k)
        S=np.zeros((128,self.k))
        Gpow=np.ones_like(G); Rpow=np.ones_like(R)
        gp=[]; rp=[]
        for p in range(self.degree):
            Gpow=Gpow*G; Rpow=Rpow*R
            gp.append(Gpow);rp.append(Rpow)
            K+=np.outer(a[p],a[p])*Gpow
            S+=(self.Cp[p]@Rpow.T)*a[p][None,:]
        D=np.linalg.solve(K,S.T).T
        loss=self.const-np.sum(D*S)
        if ret:
            return loss,Q,t,D/self.outscale[:,None],K
        E=D.T@D
        dG=np.zeros_like(G); dR=np.zeros_like(R); dt=np.zeros(self.k)
        for p in range(self.degree):
            T=D.T@self.Cp[p]
            gm=np.ones_like(G) if p==0 else gp[p-1]
            rm=np.ones_like(R) if p==0 else rp[p-1]
            dG+=(p+1)*E*np.outer(a[p],a[p])*gm
            dR-=2*(p+1)*T*a[p][:,None]*rm
            dt+=2*da[p]*((E*gp[p])@a[p]-np.sum(T*rp[p],axis=1))
        dQ=2*dG@Q+dR@self.X
        dQ=(dQ-np.sum(dQ*Q,axis=1)[:,None]*Q)/norm[:,None]
        self.evals+=1
        return loss,np.r_[dQ.ravel(),dt]

    def initialize(self,seed):
        rng=np.random.default_rng(seed)
        X=self.X
        imp=np.linalg.norm(self.Fg,axis=0)
        chosen=[int(rng.choice(128,p=imp/imp.sum()))]
        dist=np.sum((X-X[chosen[0]])**2,axis=1)
        for _ in range(1,self.k):
            pr=dist*imp
            j=int(rng.choice(128,p=pr/pr.sum()))
            chosen.append(j)
            dist=np.minimum(dist,np.sum((X-X[j])**2,axis=1))
        Q=X[chosen].copy()
        for _ in range(40):
            Q/=np.linalg.norm(Q,axis=1)[:,None]
            labels=np.argmax(X@Q.T,axis=1)
            new=Q.copy()
            for j in range(self.k):
                ix=np.where(labels==j)[0]
                if len(ix): new[j]=(X[ix]*imp[ix,None]).sum(axis=0)/imp[ix].sum()
            if np.max(np.abs(Q-new/np.linalg.norm(new,axis=1)[:,None]))<1e-8:break
            Q=new
        Q/=np.linalg.norm(Q,axis=1)[:,None]
        t=np.full(self.k,0.0)
        return np.r_[Q.ravel(),t]

    def optimize(self,seed=0,maxiter=800,init=None):
        z=self.initialize(seed) if init is None else init
        start=time.time()
        res=minimize(self.objective,z,jac=True,method='L-BFGS-B',
            bounds=[(None,None)]*(self.k*128)+[(-.8,1.5)]*self.k,
            options={'maxiter':maxiter,'ftol':1e-11,'gtol':1e-7,'maxcor':20})
        print('seed',seed,'loss',res.fun,'iters',res.nit,'evals',res.nfev,
              'sec',round(time.time()-start,2),'message',res.message,flush=True)
        return res

    def arrays(self,z):
        loss,Q,t,D,K=self.objective(z,ret=True)
        P=Q@self.Xinv
        Anew=P@(self.A/self.gam[:,None])
        bnew=P@((self.b-self.bet)/self.gam)+t
        # Analytic offset convention from stored BN scales and shifts.
        oldt=self.bet/self.gam
        oldmu=self.gam*(np.exp(-oldt**2/2)/np.sqrt(2*np.pi)+oldt*ndtr(oldt))
        newmu=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
        bf=self.w['fc1_b']+self.F@oldmu-D@newmu
        return dict(conv6_w=Anew.reshape(self.k,128,7,1).astype(np.float64),
                    conv6_b=bnew.astype(np.float64),
                    fc1_w=D.astype(np.float64),fc1_b=bf.astype(np.float64))

    def report(self,z):
        loss,Q,t,D,K=self.objective(z,ret=True)
        print('relative tensor residual',loss/self.const,'thresholds',
              np.round(np.percentile(t,[0,25,50,75,100]),3),
              'outnorm',np.linalg.norm(D),'K_condition',np.linalg.cond(K),flush=True)
        a,_=coeff(t,self.degree)
        DW=D*self.outscale[:,None]
        for p in range(min(6,self.degree)):
            cp=self.Cp[p]; dn=DW*a[p][None,:]
            ss=np.sum((cp.T@cp)*self.C**(p+1))
            nn=np.sum((dn.T@dn)*(Q@Q.T)**(p+1))
            cross=np.sum((dn.T@cp)*(Q@self.X.T)**(p+1))
            print('degree',p+1,'source',ss,'residual',ss+nn-2*cross,flush=True)
'''
Path('/work/tensor_compress.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from tensor_compress import TensorCompression
w=dict(np.load('/work/source_weights.npz'))
engine=TensorCompression(w)
z=engine.initialize(0)
val,grad=engine.objective(z)
rng=np.random.default_rng(3)
for i in rng.choice(len(z),8,replace=False):
    e=np.zeros_like(z);e[i]=1e-5
    fd=(engine.objective(z+e)[0]-engine.objective(z-e)[0])/(2e-5)
    print('gradient',i,grad[i],fd)
print('tensor target norm',engine.const,'initial residual',val)
res=engine.optimize(seed=0,maxiter=600)
engine.report(res.x)
np.save('/work/tensor_raw0.npy',res.x)
np.savez('/work/tensor_raw0.npz',**engine.arrays(res.x))
np.savez('/work/answer.npz',**engine.arrays(res.x))
