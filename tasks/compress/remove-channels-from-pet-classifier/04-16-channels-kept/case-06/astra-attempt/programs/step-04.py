# WHY: Factorize polynomial tensors made solely from source filters, BN parameters, and fc weights; check derivatives of that weight-only objective.
import numpy as np, os, textwrap
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.optimize import minimize, brentq

class TensorReduction:
    def __init__(self, rho=.75, order=8, metric_mix=.5):
        w=np.load('/work/source_weights.npz')
        d=np.load('/work/weight_geometry.npz')
        p=np.load('/work/proxies.npz')
        self.w=w; self.V=d['V']; self.b=d['b']; self.F=d['F']
        self.gamma=w['bn6_gamma'].astype(float)
        self.beta=w['bn6_beta'].astype(float)
        self.R=.25*p['raw']+.75*p['spatial5']
        ev,Q=np.linalg.eigh(self.R)
        self.root=(Q*np.sqrt(np.maximum(ev,1e-10)))@Q.T
        self.invroot=(Q/np.sqrt(np.maximum(ev,1e-10)))@Q.T
        G=w['fc2_w'].astype(float)
        G-=G.mean(0,keepdims=True)
        H=G.T@G
        H=(1-metric_mix)*np.eye(128)+metric_mix*H/(np.trace(H)/128)
        he,hq=np.linalg.eigh(H)
        self.Hroot=(hq*np.sqrt(he))@hq.T
        self.Hinvroot=(hq/np.sqrt(he))@hq.T
        self.Ft=self.Hroot@self.F
        self.order=order; self.rho=rho
        ns=np.arange(1,order+1)
        self.factors=np.sqrt((1+63*rho**ns)/(1+63*rho))
        a,_=self.coeffs(self.beta/self.gamma)
        self.O=[self.Ft*(self.gamma*a[n])[None,:] for n in range(order)]
        self.const=sum(np.sum((O@self.R**(n+1))*O) for n,O in enumerate(self.O))
        self.ridge=1e-7

    def coeffs(self,t):
        ph=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
        out=[ndtr(t)]
        der=[ph]
        for n in range(2,self.order+1):
            base=ph/np.exp(.5*gammaln(n+1))
            out.append(base*eval_hermitenorm(n-2,-t))
            der.append(base*eval_hermitenorm(n-1,-t))
        return np.array(out)*self.factors[:,None],np.array(der)*self.factors[:,None]

    def unpack(self,x):
        q=x[:16*128].reshape(16,128)
        norms=np.linalg.norm(q,axis=1)
        v=q/norms[:,None]
        return q,norms,v,x[16*128:]

    def evaluate(self,x,gradient=True):
        q,norms,v,t=self.unpack(x)
        aa,da=self.coeffs(t)
        D=self.root@v.T
        E=v@v.T
        K=np.eye(16)*self.ridge
        cross=np.zeros((128,16))
        dpow=[]; epow=[]
        for n,O in enumerate(self.O):
            dpow.append(D**(n+1)); epow.append(E**(n+1))
            cross+=(O@dpow[-1])*aa[n][None,:]
            K+=epow[-1]*np.outer(aa[n],aa[n])
        C=np.linalg.solve(K,cross.T).T
        loss=self.const-np.sum(C*cross)
        if not gradient:
            return loss,C,v,t
        CC=C.T@C
        gv=np.zeros_like(v)
        gt=np.zeros(16)
        for n,O in enumerate(self.O):
            power=n+1
            Z=O.T@C
            Dprev=np.ones_like(D) if n==0 else dpow[n-1]
            Eprev=np.ones_like(E) if n==0 else epow[n-1]
            gv-=2*power*(self.root.T@(Z*Dprev*aa[n][None,:])).T
            gv+=2*power*(CC*Eprev*np.outer(aa[n],aa[n]))@v
            gt-=2*np.sum(Z*dpow[n],axis=0)*da[n]
            gt+=2*(CC*epow[n])@aa[n]*da[n]
        gq=(gv-v*np.sum(gv*v,axis=1,keepdims=True))/norms[:,None]
        grad=np.concatenate([gq.ravel(),gt])
        return loss/self.const,grad/self.const

    def initial(self,seed=0,rotate=False):
        M=self.O[0]@self.root
        U,s,Vh=np.linalg.svd(M,full_matrices=False)
        v=Vh[:16].copy()
        C=U[:,:16]*s[:16][None,:]
        rng=np.random.default_rng(seed)
        if rotate:
            Q,_=np.linalg.qr(rng.normal(size=(16,16)))
            v=Q@v
            C=C@Q.T
        D=self.root@v.T
        qratio=np.sum(C*(self.O[1]@(D**2)),axis=0)/np.sum(C*C,axis=0)
        signs=np.where(qratio>=0,1.,-1.)
        v*=signs[:,None]
        qratio=np.abs(qratio)/self.factors[1]
        def ratio(t):
            return np.exp(-t*t/2)/np.sqrt(4*np.pi)/ndtr(t)
        ts=np.array([brentq(lambda t:ratio(t)-max(a,1e-7),-2,7) for a in qratio])
        ts=np.clip(ts,.5,4.5)
        return np.concatenate([v.ravel(),ts])

    def save(self,x,path):
        loss,Ct,v,t=self.evaluate(x,False)
        C=self.Hinvroot@Ct
        A=(v@self.invroot)/self.gamma[None,:]
        cw=(A@self.V).reshape(16,128,7,1)
        cb=A@(self.b-self.beta)+t
        tt=self.beta/self.gamma
        source_m=self.gamma*np.exp(-tt*tt/2)/np.sqrt(2*np.pi)+self.beta*ndtr(tt)
        student_m=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
        fb=self.w['fc1_b'].astype(float)+self.F@source_m-C@student_m
        np.savez(path,conv6_w=cw,conv6_b=cb,fc1_w=C,fc1_b=fb)
        return dict(relative_tensor_loss=loss/self.const,
                    thresholds=t.tolist(), max_weight=max(np.max(np.abs(a)) for a in [cw,cb,C,fb]))

    def optimize(self,x,maxiter=600):
        it=[0]
        def cb(x):
            it[0]+=1
            if it[0]%100==0:
                print('iteration',it[0],'relative tensor loss',self.evaluate(x)[0],flush=True)
        return minimize(self.evaluate,x,jac=True,method='L-BFGS-B',
                        bounds=[(None,None)]*(16*128)+[(-1.5,6.)]*16,
                        callback=cb,
                        options=dict(maxiter=maxiter,ftol=1e-12,gtol=2e-8,maxcor=20,maxls=35))
'''
open('/work/tensor_reduction.py','w').write(code)
import sys
sys.path.insert(0,'/work')
from tensor_reduction import TensorReduction
obj=TensorReduction()
x=obj.initial()
f,g=obj.evaluate(x)
rng=np.random.default_rng(428)
ix=np.r_[rng.choice(16*128,10,replace=False),16*128+np.arange(16)]
errs=[]
for j in ix:
    delta=np.zeros_like(x); delta[j]=1e-5
    fd=(obj.evaluate(x+delta)[0]-obj.evaluate(x-delta)[0])/2e-5
    errs.append(abs(fd-g[j]))
print('Derivative check max absolute discrepancy',max(errs))
print('Initial tensor-only objective',f,'thresholds',np.round(x[-16:],3))
print('constant tensor norm',obj.const)
result=obj.optimize(x,600)
print('Optimization',result.message,'iterations',result.nit,'objective',result.fun,'gradnorm',np.linalg.norm(result.jac))
np.savez('/work/tensor_state0.npz',x=result.x,fun=result.fun)
print('Candidate',obj.save(result.x,'/work/tensor_candidate0.npz'))
