# WHY: Implement a padding-aware coefficient-tensor decomposition, with no sampled network inputs.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import minimize
import time

class PaddedDecomposer:
    def __init__(self,dimension=128,degree=16,ridge=1e-5,mixture_strength=.5,alternative_weight=.2):
        G=np.load('/work/padded_geometry.npz')
        self.d=dimension; self.m=degree; self.ridge=ridge
        self.Ei=G['Ei'][:,:dimension]
        self.mp=G['mp']
        self.mp_proj=self.mp@self.Ei
        self.t0=G['t']
        self.F=G['F']; self.H=G['H']; self.ow=G['outweight']; self.hx=G['hx'][:degree]
        mix=np.load('/work/scale_mixture.npz')['scales']
        scales=[(1.,1-mixture_strength)]+[(float(s),mixture_strength/2) for s in mix]
        self.models=[]; self.meanTH=np.zeros(128); self.meanTF=np.zeros(128)
        self.total=0.
        for name,gw in [('cov0',1-alternative_weight),('cov1',alternative_weight)]:
            if gw==0: continue
            C=G[name]
            L=self.Ei.T@C@self.Ei
            B=C@self.Ei
            Ldiag=L[np.arange(8),np.arange(8)]
            sd=np.sqrt(np.array([np.diag(C[p,p]) for p in range(8)]))
            R=C/(sd[:,None,:,None]*sd[None,:,None,:])
            for scale,sw in scales:
                if sw==0: continue
                wt=gw*sw
                tau=(self.mp+self.t0[None,:])/(scale*sd)
                at,_=self.coeff(tau)
                at*=scale*sd[None,:,:]
                ct=np.mean(scale*sd*self.moment0(tau),axis=0)
                th=self.H@ct; tf=self.F@ct
                K=np.zeros((128,128)); power=np.ones_like(R)
                for m in range(degree):
                    power*=R
                    K+=self.hx[m]*np.einsum('pi,qj,pqij->ij',at[m],at[m],power,optimize=True)/64
                self.total+=wt*(np.trace(self.H@K@self.H.T)+th@th)
                self.meanTH+=wt*th; self.meanTF+=wt*tf
                self.models.append(dict(B=B,L=L,Ldiag=Ldiag,sd=sd,at=at,th=th,scale=scale,weight=wt))
        self.total-=self.meanTH@self.meanTH
        self.last=None

    def coeff(self,t):
        p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        a=np.array([ndtr(t)]+[
            p*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
            for m in range(2,self.m+1)])
        da=np.array([p]+[
            p*eval_hermitenorm(m-1,-t)/np.sqrt(factorial(m))
            for m in range(2,self.m+1)])
        return a,da

    @staticmethod
    def moment0(t):
        return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)

    def evaluate(self,z,gradient=True,details=False):
        Z=z[:24*self.d].reshape(24,self.d)
        norms=np.linalg.norm(Z,axis=1)
        U=Z/norms[:,None]; t=z[24*self.d:]
        tp=t[None,:]+self.mp_proj@U.T
        Kss=np.zeros((24,24)); Cross=np.zeros((128,24)); ms=np.zeros(24)
        cache=[]
        for model in self.models:
            L=model['L']; B=model['B']; sd=model['sd']; at=model['at']
            wt=model['weight']; scale=model['scale']
            UL=U@L
            sv=np.sqrt(np.maximum(1e-12,np.sum((U@model['Ldiag'])*U[None,:,:],axis=2)))
            X=(B@U.T)/(sd[:,None,:,None]*sv[None,:,None,:])
            Y=(UL@U.T)/(sv[:,None,:,None]*sv[None,:,None,:])
            sg=scale*sv; tau=tp/sg
            a,da=self.coeff(tau)
            hs=a*sg[None,:,:]
            mu=np.mean(sg*self.moment0(tau),axis=0)
            ms+=wt*mu
            kts=np.zeros((128,24)); kss=np.zeros((24,24))
            xp=np.ones_like(X); yp=np.ones_like(Y)
            for m in range(self.m):
                xp*=X; yp*=Y
                kts+=self.hx[m]*np.einsum('pi,qj,pqij->ij',at[m],hs[m],xp,optimize=True)/64
                kss+=self.hx[m]*np.einsum('pi,qj,pqij->ij',hs[m],hs[m],yp,optimize=True)/64
            Kss+=wt*(kss+np.outer(mu,mu))
            Cross+=wt*(self.H@kts+np.outer(model['th'],mu))
            cache.append((model,UL,sv,sg,tau,a,da,hs,mu,X,Y))
        Kss-=np.outer(ms,ms)
        Cross-=np.outer(self.meanTH,ms)
        Kss=(Kss+Kss.T)/2
        D=np.linalg.solve(Kss+self.ridge*np.eye(24),Cross.T).T
        loss=self.total-np.sum(D*Cross)
        if details:
            Fnew=D/self.ow[:,None]
            return dict(U=U,t=t,Fnew=Fnew,loss=loss,total=self.total,
                        const_correction=self.meanTF-Fnew@ms,
                        coefficient_norm=np.linalg.norm(Fnew))
        if not gradient: return loss/self.total
        gx=-2*self.H.T@D; gy=D.T@D
        gu=np.zeros_like(U); gt=np.zeros(24)
        for model,UL,sv,sg,tau,a,da,hs,mu,X,Y in cache:
            wt=model['weight']; scale=model['scale']; at=model['at']
            B=model['B']; L=model['L']; sd=model['sd']
            GX=wt*gx; GY=wt*gy
            dx=np.zeros_like(X); dy=np.zeros_like(Y)
            gas=np.zeros_like(hs)
            xp=np.ones_like(X); yp=np.ones_like(Y)
            for m in range(self.m):
                fac=self.hx[m]/64
                dx+=(m+1)*fac*xp*at[m,:,None,:,None]*hs[m,None,:,None,:]*GX[None,None,:,:]
                dy+=(m+1)*fac*yp*hs[m,:,None,:,None]*hs[m,None,:,None,:]*GY[None,None,:,:]
                xp*=X; yp*=Y
                gas[m]=fac*(np.einsum('ij,pi,pqij->qj',GX,at[m],xp,optimize=True)+
                            2*np.einsum('ij,qj,pqij->pi',GY,hs[m],yp,optimize=True))
            gmu=2*wt*(D.T@(D@(mu-ms)-(model['th']-self.meanTH)))/8
            phi=np.exp(-tau*tau/2)/np.sqrt(2*np.pi)
            gtp=np.sum(gas*da,axis=0)+gmu[None,:]*ndtr(tau)
            gsv=scale*(np.sum(gas*(a-tau[None,:,:]*da),axis=0)+gmu[None,:]*phi)
            gsv-=np.sum(dx*X,axis=(0,2))/sv
            gsv-=(np.sum(dy*Y,axis=(1,3))+np.sum(dy*Y,axis=(0,2)))/sv
            drx=dx/(sd[:,None,:,None]*sv[None,:,None,:])
            dry=dy/(sv[:,None,:,None]*sv[None,:,None,:])
            gu+=np.sum(drx.transpose(0,1,3,2)@B,axis=(0,1))
            gu+=np.sum(dry@(U@L.transpose(0,1,3,2))+
                       dry.transpose(0,1,3,2)@UL,axis=(0,1))
            gu+=np.sum((gsv/sv)[:,:,None]*(U@model['Ldiag']),axis=0)
            gu+=gtp.T@self.mp_proj
            gt+=gtp.sum(0)
        gz=(gu-np.sum(gu*U,axis=1)[:,None]*U)/norms[:,None]
        gradient=np.r_[gz.ravel(),gt]/self.total
        self.last=(loss,np.linalg.norm(gradient))
        return loss/self.total,gradient

def optimize(start,tag='padded',dimension=128,maxiter=1200,**kw):
    obj=PaddedDecomposer(dimension=dimension,**kw)
    print(tag,'initial',obj.evaluate(start,gradient=False),'total',obj.total,flush=True)
    st=time.time(); count=[0]
    def callback(z):
        count[0]+=1
        if count[0]%25==0:
            print(tag,'iteration',count[0],'residual',obj.last[0]/obj.total,
                  'seconds',round(time.time()-st,1),flush=True)
    res=minimize(obj.evaluate,start,jac=True,method='L-BFGS-B',
                 bounds=[(None,None)]*(24*dimension)+[(-1.5,8.)]*24,
                 callback=callback,options=dict(maxiter=maxiter,ftol=1e-11,
                                                gtol=2e-7,maxcor=20))
    out=obj.evaluate(res.x,details=True)
    print(tag,'done',res.message,'residual',out['loss']/out['total'],
          'F norm',out['coefficient_norm'],'thresholds',np.round(out['t'],3),
          'seconds',round(time.time()-st,1),flush=True)
    np.savez('/work/'+tag+'.npz',z=res.x,**out)
    return res.x,out
'''
Path('/work/padded_decompose.py').write_text(code)
exec(compile(code,'/work/padded_decompose.py','exec'))
obj=PaddedDecomposer(degree=16)
z=np.load('/work/robust_full.npz')['z']
f,g=obj.evaluate(z)
rng=np.random.default_rng(80)
v=rng.standard_normal(z.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.evaluate(z+eps*v,gradient=False)-obj.evaluate(z-eps*v,gradient=False))/(2*eps)
print('analytic derivative',g@v,'finite difference',fd,'initial residual',f)
st=time.time()
obj.evaluate(z)
print('objective/gradient seconds',time.time()-st)
