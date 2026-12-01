# WHY: Factor the same source weight tensors under several fixed, weight-derived metrics; no network behavior is sampled or fitted.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from tensor_compress import TensorCompression,coeff
import time

class RobustTensorCompression(TensorCompression):
    def __init__(self,w,metrics,weights,degree=12,ridge=.001):
        self.metric_weights=np.asarray(weights,dtype=float)
        self.metric_weights/=self.metric_weights.sum()
        Cbar=sum(a*C for a,C in zip(self.metric_weights,metrics))
        super().__init__(w,C=Cbar,degree=degree,ridge=ridge)
        self.metrics=metrics
        self.Xs=[];self.transforms=[]
        for C in metrics:
            ev,U=np.linalg.eigh(C)
            X=U*np.sqrt(np.maximum(ev,1e-9))[None,:]
            self.Xs.append(X)
            self.transforms.append(self.Xinv@X)
        self.const=sum(wt*sum(np.sum((cp.T@cp)*C**(p+1))
            for p,cp in enumerate(self.Cp)) for wt,C in zip(self.metric_weights,metrics))

    def objective(self,z,ret=False):
        q0=z[:self.k*128].reshape(self.k,128)
        norm=np.linalg.norm(q0,axis=1)
        Q=q0/norm[:,None]
        t=z[self.k*128:]
        K=self.ridge*np.eye(self.k)
        S=np.zeros((128,self.k))
        cache=[];mubar=np.zeros(self.k)
        for wt,X,B in zip(self.metric_weights,self.Xs,self.transforms):
            J=Q@B
            ss=np.linalg.norm(J,axis=1)
            q=J/ss[:,None]
            u=t/ss
            a,da=coeff(u,self.degree)
            b=a*ss[None,:]
            mu=ss*np.exp(-u*u/2)/np.sqrt(2*np.pi)+t*ndtr(u)
            mubar+=wt*mu
            G=q@q.T;R=q@X.T
            gp=[];rp=[]
            Gpow=np.ones_like(G);Rpow=np.ones_like(R)
            for p in range(self.degree):
                Gpow=Gpow*G;Rpow=Rpow*R
                gp.append(Gpow);rp.append(Rpow)
                K+=wt*np.outer(b[p],b[p])*Gpow
                S+=wt*(self.Cp[p]@Rpow.T)*b[p][None,:]
            cache.append((wt,X,B,q,ss,u,a,da,b,mu,G,R,gp,rp))
        for item in cache:
            wt=item[0];mu=item[9]
            dm=mu-mubar
            K+=wt*np.outer(dm,dm)
        D=np.linalg.solve(K,S.T).T
        loss=self.const-np.sum(D*S)
        if ret:return loss,Q,t,D/self.outscale[:,None],K,mubar
        E=D.T@D
        dQ=np.zeros_like(Q);dt=np.zeros(self.k)
        for wt,X,B,q,ss,u,a,da,b,mu,G,R,gp,rp in cache:
            dG=np.zeros_like(G);dR=np.zeros_like(R)
            ds=np.zeros(self.k);dtt=np.zeros(self.k)
            for p in range(self.degree):
                T=D.T@self.Cp[p]
                gm=np.ones_like(G) if p==0 else gp[p-1]
                rm=np.ones_like(R) if p==0 else rp[p-1]
                dG+=(p+1)*E*np.outer(b[p],b[p])*gm
                dR-=2*(p+1)*T*b[p][:,None]*rm
                db=2*((E*gp[p])@b[p]-np.sum(T*rp[p],axis=1))
                ds+=db*(a[p]-u*da[p])
                dtt+=db*da[p]
            dq=2*dG@q+dR@X
            dmu=2*E@(mu-mubar)
            ds+=dmu*np.exp(-u*u/2)/np.sqrt(2*np.pi)
            dtt+=dmu*ndtr(u)
            dJ=(dq-np.sum(dq*q,axis=1)[:,None]*q)/ss[:,None]+ds[:,None]*q
            dQ+=wt*dJ@B.T
            dt+=wt*dtt
        dQ=(dQ-np.sum(dQ*Q,axis=1)[:,None]*Q)/norm[:,None]
        self.evals+=1
        return loss,np.r_[dQ.ravel(),dt]

    def arrays(self,z):
        loss,Q,t,D,K,mubar=self.objective(z,ret=True)
        P=Q@self.Xinv
        Anew=P@(self.A/self.gam[:,None])
        bnew=P@((self.b-self.bet)/self.gam)+t
        oldt=self.bet/self.gam
        oldmu=self.gam*(np.exp(-oldt**2/2)/np.sqrt(2*np.pi)+oldt*ndtr(oldt))
        bf=self.w['fc1_b']+self.F@oldmu-D@mubar
        return dict(conv6_w=Anew.reshape(self.k,128,7,1).astype(np.float64),
                    conv6_b=bnew.astype(np.float64),
                    fc1_w=D.astype(np.float64),fc1_b=bf.astype(np.float64))

    def report(self,z):
        loss,Q,t,D,K,mubar=self.objective(z,ret=True)
        print('robust total',loss,'relative',loss/self.const,'t percentiles',
            np.percentile(t,[0,25,50,75,100]),'outnorm',np.linalg.norm(D),flush=True)
        DW=D*self.outscale[:,None]
        for wt,X,B,C in zip(self.metric_weights,self.Xs,self.transforms,self.metrics):
            J=Q@B;ss=np.linalg.norm(J,axis=1);q=J/ss[:,None];u=t/ss
            a,_=coeff(u,self.degree);b=a*ss[None,:]
            residuals=[];targets=[]
            for p in range(self.degree):
                cp=self.Cp[p];dn=DW*b[p][None,:]
                sc=np.sum((cp.T@cp)*C**(p+1))
                nn=np.sum((dn.T@dn)*(q@q.T)**(p+1))
                cross=np.sum((dn.T@cp)*(q@X.T)**(p+1))
                targets.append(sc);residuals.append(sc+nn-2*cross)
            print('metric weight',wt,'residual',sum(residuals),'relative',sum(residuals)/sum(targets),
                  'degree1-4',np.round(residuals[:4],4),flush=True)
'''
Path('/work/robust_compress.py').write_text(code)
import sys,numpy as np
sys.path.insert(0,'/work')
from robust_compress import RobustTensorCompression
w=dict(np.load('/work/source_weights.npz'))
ms=dict(np.load('/work/weight_metrics.npz'))
Cs=[ms['raw'],ms['path_0.0'],ms['path_0.6']]
ws=[.25,.25,.5]
eng=RobustTensorCompression(w,Cs,ws)
z=eng.initialize(0);v,g=eng.objective(z)
rng=np.random.default_rng(1)
for i in list(rng.choice(3584,4,replace=False))+[3584,3590,3605,3611]:
    e=np.zeros_like(z);e[i]=1e-5
    fd=(eng.objective(z+e)[0]-eng.objective(z-e)[0])/(2e-5)
    print('gradient',i,g[i],fd)
best=(float('inf'),None)
for seed in range(12):
    res=eng.optimize(seed,maxiter=900)
    if res.fun<best[0]:best=(res.fun,res.x.copy())
eng.report(best[1])
np.save('/work/tensor_robust_best.npy',best[1])
np.savez('/work/tensor_robust_best.npz',**eng.arrays(best[1]))
np.savez('/work/answer.npz',**eng.arrays(best[1]))
P=(best[1][:3584].reshape(28,128)/np.linalg.norm(best[1][:3584].reshape(28,128),axis=1)[:,None])@eng.Xinv
print('mixing negative/positive mass',np.sum(np.maximum(-P,0))/np.sum(np.maximum(P,0)))
print('mixing row sums',np.percentile(P.sum(axis=1),[0,25,50,75,100]))
print('stored tensor objective weights',ws)
