# WHY: Optimize a common 16-channel factorization across weight-derived tensor metrics and BN-consistent scalar variance models, without any behavioral data.
import sys, numpy as np
sys.path.insert(0,'/work')
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.optimize import minimize
from tensor_reduction import TensorReduction

class RobustReduction:
    def __init__(self, order=10, rho=.70, metric_mix=.5, mixture=True):
        base=TensorReduction(order=order,rho=rho,metric_mix=metric_mix)
        self.w=base.w; self.V=base.V; self.b=base.b; self.F=base.F
        self.gamma=base.gamma; self.beta=base.beta
        self.Ft=base.Ft; self.Hroot=base.Hroot; self.Hinvroot=base.Hinvroot
        self.order=order; self.factors=base.factors
        p=np.load('/work/proxies.npz')
        rc=np.load('/work/channel_proxy.npz')['R']
        geometries=[(.20,p['raw']),(.35,p['spatial5']),(.45,rc)]
        self.refR=sum(w*r for w,r in geometries)
        ev,Q=np.linalg.eigh(self.refR)
        self.root=(Q*np.sqrt(np.maximum(ev,1e-10)))@Q.T
        self.invroot=(Q/np.sqrt(np.maximum(ev,1e-10)))@Q.T
        scales=[(1.,1.)] if not mixture else [(.5,1.),(.25,.6),(.25,np.sqrt(1.64))]
        self.models=[]
        self.const=0.
        for wg,R in geometries:
            ev,Q=np.linalg.eigh(R)
            root=(Q*np.sqrt(np.maximum(ev,1e-10)))@Q.T
            for ws,s in scales:
                sig=self.gamma*s
                a,_=self.coeffs(self.beta/sig)
                O=[self.Ft*(sig*a[n])[None,:] for n in range(order)]
                mu=sig*np.exp(-.5*(self.beta/sig)**2)/np.sqrt(2*np.pi)+self.beta*ndtr(self.beta/sig)
                targetmean=self.Ft@mu
                wt=wg*ws
                self.models.append(dict(weight=wt,R=R,root=root,scale=s,O=O,mean=targetmean))
                self.const+=wt*sum(np.sum((on@R**(n+1))*on) for n,on in enumerate(O))
        self.mean_source=sum(m['weight']*m['mean'] for m in self.models)
        self.const+=sum(m['weight']*np.sum((m['mean']-self.mean_source)**2) for m in self.models)
        self.ridge=1e-7

    def coeffs(self,t):
        ph=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
        out=[ndtr(t)]; der=[ph]
        for n in range(2,self.order+1):
            base=ph/np.exp(.5*gammaln(n+1))
            out.append(base*eval_hermitenorm(n-2,-t))
            der.append(base*eval_hermitenorm(n-1,-t))
        return np.array(out)*self.factors[:,None],np.array(der)*self.factors[:,None]

    def unpack(self,x):
        q=x[:2048].reshape(16,128)
        norms=np.linalg.norm(q,axis=1)
        v=q/norms[:,None]
        B=v@self.invroot
        return q,norms,v,B,x[2048:]

    def evaluate(self,x,gradient=True):
        q,norms,vref,B,mu=self.unpack(x)
        K=np.eye(16)*self.ridge
        cross=np.zeros((128,16))
        cache=[]
        for m in self.models:
            wt=m['weight']; root=m['root']; scale=m['scale']
            raw=B@(scale*root)
            sig=np.linalg.norm(raw,axis=1)
            u=raw/sig[:,None]; tau=mu/sig
            aa0,da=self.coeffs(tau)
            aa=aa0*sig[None,:]
            dsig=aa0-da*tau[None,:]
            D=root@u.T; E=u@u.T
            dp=[]; ep=[]
            for n,O in enumerate(m['O']):
                dp.append(D**(n+1)); ep.append(E**(n+1))
                cross+=wt*(O@dp[-1])*aa[n][None,:]
                K+=wt*ep[-1]*np.outer(aa[n],aa[n])
            phi=np.exp(-.5*tau*tau)/np.sqrt(2*np.pi)
            prob=ndtr(tau)
            mean=sig*phi+mu*prob
            cache.append(dict(m=m,u=u,sig=sig,aa=aa,da=da,dsig=dsig,D=D,E=E,
                              dp=dp,ep=ep,phi=phi,prob=prob,mean=mean))
        avgmean=sum(c['m']['weight']*c['mean'] for c in cache)
        for c in cache:
            wt=c['m']['weight']
            sm=c['mean']-avgmean
            tm=c['m']['mean']-self.mean_source
            K+=wt*np.outer(sm,sm)
            cross+=wt*np.outer(tm,sm)
        C=np.linalg.solve(K,cross.T).T
        loss=self.const-np.sum(C*cross)
        if not gradient: return loss,C,B,mu,avgmean
        CC=C.T@C
        gB=np.zeros_like(B); gmu=np.zeros(16)
        for c in cache:
            m=c['m']; wt=m['weight']; u=c['u']; sig=c['sig']
            aa=c['aa']; da=c['da']; dsig=c['dsig']
            gu=np.zeros_like(u); gs=np.zeros(16); gm=np.zeros(16)
            for n,O in enumerate(m['O']):
                power=n+1; Z=O.T@C
                Dprev=np.ones_like(c['D']) if n==0 else c['dp'][n-1]
                Eprev=np.ones_like(c['E']) if n==0 else c['ep'][n-1]
                gu-=2*wt*power*(m['root'].T@(Z*Dprev*aa[n][None,:])).T
                gu+=2*wt*power*(CC*Eprev*np.outer(aa[n],aa[n]))@u
                ga=2*wt*(-np.sum(Z*c['dp'][n],axis=0)+(CC*c['ep'][n])@aa[n])
                gs+=ga*dsig[n]
                gm+=ga*da[n]
            mean_grad=2*wt*C.T@(C@(c['mean']-avgmean)-(m['mean']-self.mean_source))
            gs+=mean_grad*c['phi']; gm+=mean_grad*c['prob']
            graw=(gu-u*np.sum(gu*u,axis=1,keepdims=True))/sig[:,None]+u*gs[:,None]
            gB+=graw@(m['scale']*m['root']).T
            gmu+=gm
        gv=gB@self.invroot.T
        gq=(gv-vref*np.sum(gv*vref,axis=1,keepdims=True))/norms[:,None]
        return loss/self.const,np.r_[gq.ravel(),gmu]/self.const

    def from_old(self,x,old):
        _,_,v,mu=old.unpack(x)
        B=v@old.invroot
        q=B@self.root
        norm=np.linalg.norm(q,axis=1)
        return np.r_[(q/norm[:,None]).ravel(),mu/norm]

    def optimize(self,x,maxiter=700):
        it=[0]
        def cb(x):
            it[0]+=1
            if it[0]%100==0:
                print('iteration',it[0],'robust tensor residual',self.evaluate(x)[0],flush=True)
        return minimize(self.evaluate,x,jac=True,method='L-BFGS-B',
                        bounds=[(None,None)]*2048+[(-1.5,6.)]*16,
                        callback=cb,options=dict(maxiter=maxiter,ftol=1e-12,gtol=3e-8,maxcor=20,maxls=35))

    def save(self,x,path):
        loss,Ct,B,mu,mean=self.evaluate(x,False)
        C=self.Hinvroot@Ct
        A=B/self.gamma[None,:]
        cw=(A@self.V).reshape(16,128,7,1)
        cb=A@(self.b-self.beta)+mu
        fb=self.w['fc1_b'].astype(float)+self.Hinvroot@(self.mean_source-Ct@mean)
        np.savez(path,conv6_w=cw,conv6_b=cb,fc1_w=C,fc1_b=fb)
        return dict(relative_tensor_loss=loss/self.const, thresholds=mu.tolist(),
                    max_weight=max(np.max(np.abs(a)) for a in [cw,cb,C,fb]))
'''
open('/work/robust_reduction.py','w').write(code)
from robust_reduction import RobustReduction
from tensor_reduction import TensorReduction
old=TensorReduction()
obj=RobustReduction()
x=obj.from_old(np.load('/work/tensor_best.npz')['x'],old)
f,g=obj.evaluate(x)
rng=np.random.default_rng(718)
idx=np.r_[rng.choice(2048,12,False),2048+np.arange(16)]
err=[]
for j in idx:
    e=np.zeros_like(x); e[j]=1e-5
    fd=(obj.evaluate(x+e)[0]-obj.evaluate(x-e)[0])/2e-5
    err.append(abs(fd-g[j]))
print('Robust derivative max absolute discrepancy',max(err))
print('Starting robust weight objective',f)
res=obj.optimize(x,800)
np.savez('/work/robust_state.npz',x=res.x,fun=res.fun)
print('Finished',res.message,'iterations',res.nit,'objective',res.fun)
print(obj.save(res.x,'/work/robust_candidate.npz'))
