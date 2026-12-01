# WHY: Implement a robust multi-metric weight-tensor factorization and verify its analytic derivatives.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import minimize
import time

class RobustDecomposer:
    def __init__(self,dimension=64,degree=20,ridge=1e-5,mixture_strength=.5,alternative_weight=.2):
        G=np.load('/work/tensor_geometry.npz')
        A=np.load('/work/alternative_metrics.npz')
        mixture=np.load('/work/scale_mixture.npz')
        self.d=dimension; self.m=degree; self.ridge=ridge
        self.Ei=G['Ei'][:,:dimension]
        self.E=G['E'][:,:dimension]
        self.F=G['F']; self.H=G['H']; self.ow=G['outweight']
        self.hx=G['hx'][:degree]
        self.wlag=np.r_[G['wy'],G['wy'][1:]]
        self.t0=G['t']
        self.models=[]
        gs=[(G['R'],1-alternative_weight),(A['0.6'],alternative_weight)]
        scales=[(1.,1-mixture_strength)]+[(float(s),mixture_strength/2) for s in mixture['scales']]
        self.meanTH=np.zeros(128)
        self.meanTF=np.zeros(128)
        total_uncentered=0.
        for R,gw in gs:
            if gw==0: continue
            rs=np.concatenate([R,R[1:].transpose(0,2,1)],axis=0)
            B=rs@self.Ei
            L=self.Ei.T@rs@self.Ei
            for scale,sw in scales:
                if sw==0: continue
                wt=gw*sw
                at,_=self.coeff(self.t0/scale)
                at*=scale
                ct=scale*self.moment0(self.t0/scale)
                th=self.H@ct
                tf=self.F@ct
                K=np.zeros((128,128))
                power=np.ones_like(rs)
                for m in range(degree):
                    power*=rs
                    P=np.einsum('l,lij->ij',self.wlag,power)
                    K+=self.hx[m]*np.outer(at[m],at[m])*P
                total_uncentered+=wt*(np.trace(self.H@K@self.H.T)+th@th)
                self.meanTH+=wt*th
                self.meanTF+=wt*tf
                self.models.append(dict(B=B,L=L,scale=scale,weight=wt,at=at,th=th))
        self.total=total_uncentered-self.meanTH@self.meanTH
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
        zn=np.linalg.norm(Z,axis=1)
        U=Z/zn[:,None]
        t=z[24*self.d:]
        Kss=np.zeros((24,24))
        Cross=np.zeros((128,24))
        ms=np.zeros(24)
        cache=[]
        for model in self.models:
            B=model['B']; L=model['L']
            scale=model['scale']; wt=model['weight']; at=model['at']
            UL=U@L
            sv=np.sqrt(np.maximum(1e-12,np.sum((U@L[0])*U,axis=1)))
            X=(B@U.T)/sv[None,None,:]
            Y=(UL@U.T)/(sv[None,:,None]*sv[None,None,:])
            sg=scale*sv
            tau=t/sg
            a,da=self.coeff(tau)
            hs=a*sg[None,:]
            mu=sg*self.moment0(tau)
            ms+=wt*mu
            powerx=np.ones_like(X); powery=np.ones_like(Y)
            kts=np.zeros((128,24)); kss=np.zeros((24,24))
            px=[]; py=[]
            for m in range(self.m):
                powerx*=X; powery*=Y
                P=np.einsum('l,lij->ij',self.wlag,powerx)
                Q=np.einsum('l,lij->ij',self.wlag,powery)
                px.append(P); py.append(Q)
                kts+=self.hx[m]*at[m,:,None]*hs[m,None,:]*P
                kss+=self.hx[m]*np.outer(hs[m],hs[m])*Q
            Kss+=wt*(kss+np.outer(mu,mu))
            Cross+=wt*(self.H@kts+np.outer(model['th'],mu))
            cache.append((model,sv,sg,tau,a,da,hs,mu,X,Y,UL,px,py))
        Kss-=np.outer(ms,ms)
        Cross-=np.outer(self.meanTH,ms)
        Kss=(Kss+Kss.T)/2
        reg=Kss+self.ridge*np.eye(24)
        D=np.linalg.solve(reg,Cross.T).T
        loss=self.total-np.sum(D*Cross)
        if details:
            Fnew=D/self.ow[:,None]
            return dict(U=U,t=t,Fnew=Fnew,loss=loss,total=self.total,
                        const_correction=self.meanTF-Fnew@ms,
                        coefficient_norm=np.linalg.norm(Fnew))
        if not gradient: return loss/self.total
        gx=-2*self.H.T@D
        gy=D.T@D
        gu=np.zeros_like(U); gt=np.zeros(24)
        for model,sv,sg,tau,a,da,hs,mu,X,Y,UL,px,py in cache:
            B=model['B']; L=model['L']; wt=model['weight']
            scale=model['scale']; at=model['at']
            GX=wt*gx; GY=wt*gy
            dx=np.zeros_like(X); dy=np.zeros_like(Y)
            gas=np.zeros_like(hs)
            xp=np.ones_like(X); yp=np.ones_like(Y)
            for m in range(self.m):
                n=m+1
                dx+=n*self.wlag[:,None,None]*xp*(
                    GX*self.hx[m]*at[m,:,None]*hs[m,None,:])[None,:,:]
                dy+=n*self.wlag[:,None,None]*yp*(
                    GY*self.hx[m]*np.outer(hs[m],hs[m]))[None,:,:]
                gas[m]=self.hx[m]*(
                    np.sum(GX*px[m]*at[m,:,None],axis=0)+
                    2*((GY*py[m])@hs[m]))
                xp*=X; yp*=Y
            gmu=2*wt*(D.T@(D@(mu-ms)-(model['th']-self.meanTH)))
            phi=np.exp(-tau*tau/2)/np.sqrt(2*np.pi)
            gt+=np.sum(gas*da,axis=0)+gmu*ndtr(tau)
            gsv=scale*(np.sum(gas*(a-tau[None,:]*da),axis=0)+gmu*phi)
            gsv-=np.sum(dx*X,axis=(0,1))/sv
            gsv-=(np.sum(dy*Y,axis=(0,1))+np.sum(dy*Y,axis=(0,2)))/sv
            drx=dx/sv[None,None,:]
            dry=dy/(sv[None,:,None]*sv[None,None,:])
            gu+=np.sum(drx.transpose(0,2,1)@B,axis=0)
            gu+=np.sum(dry@(U@L.transpose(0,2,1))+
                       dry.transpose(0,2,1)@UL,axis=0)
            gu+=(gsv/sv)[:,None]*(U@L[0])
        gz=(gu-np.sum(gu*U,axis=1)[:,None]*U)/zn[:,None]
        grad=np.r_[gz.ravel(),gt]/self.total
        self.last=(loss,np.linalg.norm(grad))
        return loss/self.total,grad

def optimize(start,tag='robust',dimension=64,maxiter=1200,**kw):
    obj=RobustDecomposer(dimension=dimension,**kw)
    print(tag,'initial residual',obj.evaluate(start,gradient=False),flush=True)
    st=time.time(); count=[0]
    def callback(z):
        count[0]+=1
        if count[0]%50==0:
            print(tag,'iteration',count[0],'residual',obj.last[0]/obj.total,
                  'seconds',round(time.time()-st,1),flush=True)
    result=minimize(obj.evaluate,start,jac=True,method='L-BFGS-B',
                    bounds=[(None,None)]*(24*dimension)+[(-1.5,3.)]*24,
                    callback=callback,options=dict(maxiter=maxiter,ftol=1e-11,
                                                   gtol=2e-7,maxcor=20))
    out=obj.evaluate(result.x,details=True)
    print(tag,'done',result.message,'residual',out['loss']/out['total'],
          'norm',out['coefficient_norm'],'thresholds',np.round(out['t'],3),
          'seconds',round(time.time()-st,1),flush=True)
    np.savez('/work/'+tag+'.npz',z=result.x,**out)
    return result.x,out
'''
Path('/work/robust_decompose.py').write_text(code)
exec(compile(code,'/work/robust_decompose.py','exec'))
z=np.load('/work/tensor_seed19.npz')['z']
obj=RobustDecomposer()
f,g=obj.evaluate(z)
rng=np.random.default_rng(731)
v=rng.standard_normal(z.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.evaluate(z+eps*v,gradient=False)-obj.evaluate(z-eps*v,gradient=False))/(2*eps)
print('analytic derivative',g@v,'finite difference',fd,'relative residual',f)
st=time.time()
for _ in range(3): obj.evaluate(z)
print('seconds per evaluation',(time.time()-st)/3)
