# WHY: Implement robust weight-tensor compression across fixed weight-derived metrics.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr
from tensor_compress import coefficients

class RobustWeightCompression:
    def __init__(self, Rs, probabilities, H, metric, tsource, k=20,
                 evenweight=.5, ridge=1e-4, meanweight=8.):
        self.Rs=Rs; self.prob=np.asarray(probabilities); self.H=H; self.k=k
        self.ridge=ridge; self.meanweight=meanweight; self.d=H.shape[1]
        self.R=sum(p*R for p,R in zip(self.prob,Rs))
        ev,U=np.linalg.eigh(self.R)
        self.X=U*np.sqrt(np.maximum(ev,1e-10))[None,:]
        self.Xinv=(U/np.sqrt(np.maximum(ev,1e-10))[None,:]).T
        self.Xs=[]; self.Ts=[]
        for R in Rs:
            e,V=np.linalg.eigh(R)
            X=V*np.sqrt(np.maximum(e,1e-10))[None,:]
            self.Xs.append(X); self.Ts.append(self.Xinv@X)
        em,Um=np.linalg.eigh(metric)
        self.L=(Um*np.sqrt(np.maximum(em,0))[None,:]).T@H
        self.ac,_=coefficients(tsource)
        self.orders=len(self.ac)
        self.weights=np.r_[1.,np.full(self.orders-1,evenweight)]
        self.source_mean=np.exp(-tsource**2/2)/np.sqrt(2*np.pi)+tsource*ndtr(tsource)
        self.constant=0.
        for p,R in zip(self.prob,self.Rs):
            K=np.zeros_like(R)
            for n in range(1,self.orders+1):
                K+=self.weights[n-1]*np.outer(self.ac[n-1],self.ac[n-1])*R**n
            self.constant+=p*np.sum((self.L.T@self.L)*K)
    def unpack(self,z):
        raw=z[:self.k*self.d].reshape(self.k,self.d)
        norm=np.sqrt(np.sum(raw*raw,axis=1,keepdims=True)+1e-30)
        return raw/norm,z[self.k*self.d:],norm
    def pack(self,P,delta):
        raw=P@self.X
        s=np.linalg.norm(raw,axis=1)
        return np.r_[(raw/s[:,None]).ravel(),delta/s]
    def evaluate(self,z,detail=False):
        V,t,norm=self.unpack(z)
        states=[]; Kts=np.zeros((self.d,self.k)); Kss=np.zeros((self.k,self.k))
        muavg=np.zeros(self.k)
        for p,X,T in zip(self.prob,self.Xs,self.Ts):
            U=V@T; r=np.linalg.norm(U,axis=1); v=U/r[:,None]; tau=t/r
            c0,dc=coefficients(tau,self.orders); cs=c0*r[None,:]
            phi=np.exp(-tau*tau/2)/np.sqrt(2*np.pi)
            mu=r*phi+t*ndtr(tau)
            P=X@v.T; S=v@v.T
            kt=np.zeros_like(Kts); ks=np.zeros_like(Kss)
            dP=np.zeros_like(P); dS=np.zeros_like(S)
            for n in range(1,self.orders+1):
                w=self.weights[n-1]; a=self.ac[n-1]; c=cs[n-1]
                ac=np.outer(a,c); cc=np.outer(c,c)
                kt+=w*ac*P**n; ks+=w*cc*S**n
                dP+=w*n*ac*P**(n-1); dS+=w*n*cc*S**(n-1)
            Kts+=p*kt; Kss+=p*ks; muavg+=p*mu
            states.append((p,X,T,r,v,tau,c0,dc,cs,phi,mu,P,S,dP,dS))
        for st in states:
            p=st[0]; dm=st[10]-muavg
            Kss+=p*self.meanweight*np.outer(dm,dm)
        factor=cho_factor(Kss+self.ridge*np.eye(self.k),lower=True,check_finite=False)
        C=self.L@Kts
        B=cho_solve(factor,C.T,check_finite=False).T
        val=self.constant-np.sum(C*B)
        if detail:
            Bout=cho_solve(factor,(self.H@Kts).T,check_finite=False).T
            bias=self.H@self.source_mean-Bout@muavg
            return dict(V=V,t=t,Pmix=V@self.Xinv,B=Bout,bias=bias,
                        objective=val/self.constant,mean=muavg)
        GP=-2*(self.L.T@B); GS=B.T@B
        gV=np.zeros_like(V); gt=np.zeros_like(t)
        for st in states:
            p,X,T,r,v,tau,c0,dc,cs,phi,mu,P,S,dP,dS=st
            gp=p*GP; gs=p*GS
            gv=(gp*dP).T@X+2*(gs*dS)@v
            gc=np.zeros_like(cs)
            for n in range(1,self.orders+1):
                w=self.weights[n-1]
                gc[n-1]=w*(np.sum(gp*self.ac[n-1,:,None]*P**n,axis=0)
                           +2*np.sum(gs*cs[n-1,None,:]*S**n,axis=1))
            gmu=2*p*self.meanweight*(GS@(mu-muavg))
            gr=np.sum(gc*(c0-tau[None,:]*dc),axis=0)+gmu*phi
            gt+=np.sum(gc*dc,axis=0)+gmu*ndtr(tau)
            gu=(gv-np.sum(gv*v,axis=1,keepdims=True)*v)/r[:,None]+gr[:,None]*v
            gV+=gu@T.T
        gV=(gV-np.sum(gV*V,axis=1,keepdims=True)*V)/norm
        return val/self.constant,np.r_[gV.ravel(),gt]/self.constant
    def optimize(self,z,maxiter=1000):
        bounds=[(None,None)]*(self.k*self.d)+[(-.65,2.)]*self.k
        return minimize(self.evaluate,z,jac=True,method="L-BFGS-B",bounds=bounds,
                        options=dict(maxiter=maxiter,ftol=2e-12,gtol=3e-7,maxcor=25,maxls=40))
'''
Path("/work/robust_compress.py").write_text(code)
import numpy as np,sys
sys.path.insert(0,"/work")
from robust_compress import RobustWeightCompression
D=np.load("/work/objective.npz"); G=np.load("/work/geometry.npz")
names=["euclidean","conv5_rho0.0","conv5_rho0.5","conv5_rho0.8"]
probs=np.array([.2,.2,.4,.2])
np.savez("/work/robust_settings.npz",names=np.array(names),probabilities=probs)
obj=RobustWeightCompression([G[n] for n in names],probs,D["H"],D["M"],D["t"])
Z=np.load("/work/best_decomposition.npz")
z=obj.pack(Z["Pmix"],Z["t"])
val,grad=obj.evaluate(z)
rng=np.random.default_rng(345)
for j in range(4):
    direction=rng.normal(size=z.shape); direction/=np.linalg.norm(direction)
    eps=2e-5
    num=(obj.evaluate(z+eps*direction)[0]-obj.evaluate(z-eps*direction)[0])/(2*eps)
    print("robust gradient check",j,"numeric",num,"analytic",grad@direction,"difference",num-grad@direction)
print("Initial robust weight objective",val)
