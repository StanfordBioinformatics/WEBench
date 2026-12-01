
import numpy as np
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import minimize
from math import factorial

class TensorFactorizer:
    def __init__(self, orders=6, trace_weight=1.0):
        self.Z=np.load('/work/source.npz')
        geo=np.load('/work/upstream_weight_geometry.npz')
        self.mass=8*geo['mass']
        self.X=geo['X']; self.Xi=geo['Xi']; self.P=geo['P']
        self.E=np.einsum('id,pde->pie',self.X,self.P,optimize=True)
        self.Fsource=self.Z['fc1_w']
        metric=np.load('/work/classifier_metric.npz')
        self.S=metric['S']; self.Si=metric['Si']
        self.F=self.S@self.Fsource
        self.trace_weight=trace_weight
        self.gam=self.Z['bn6_gamma']; self.bet=self.Z['bn6_beta']
        self.orders=orders
        self.H=[None]+[self.F*(self.gam*geo['H'][n])[None,:] for n in range(1,orders+1)]
        self.weights=np.array([0.]+[float(factorial(n)) for n in range(1,orders+1)])
        G=geo['G']
        self.const=np.array([0.]+[self.weights[n]*np.sum((self.H[n].T@self.H[n])*np.einsum('p,pij->ij',self.mass,G**n,optimize=True)) for n in range(1,orders+1)])
        self.trace_target=self.H[2].sum(axis=1)
        self.ridge=1e-7
        self.calls=0

    def ratios(self,t):
        p=ndtr(t); phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        r=np.ones((self.orders+1,len(t)))
        dr=np.zeros_like(r)
        for n in range(2,self.orders+1):
            hn=(-1)**n*phi*eval_hermitenorm(n-2,t)/factorial(n)
            dh=(-1)**(n+1)*phi*eval_hermitenorm(n-1,t)/factorial(n)
            r[n]=hn/p
            dr[n]=dh/p-r[n]*phi/p
        return r,dr

    def unpack(self,z):
        u=z[:-12].reshape(12,128)
        norms=np.maximum(np.linalg.norm(u,axis=1),1e-12)
        return u/norms[:,None],z[-12:],norms

    def objective(self,z,detail=False):
        v,t,norms=self.unpack(z)
        r,dr=self.ratios(t)
        S=np.einsum('pid,jd->pij',self.E,v,optimize=True)
        VP=np.einsum('jd,pde->pje',v,self.P,optimize=True)
        Q=np.einsum('pjd,kd->pjk',VP,v,optimize=True)
        powers_s=[None]+[S**n for n in range(1,self.orders+1)]
        powers_q=[None]+[Q**n for n in range(1,self.orders+1)]
        Sb=[None]+[np.einsum('p,pij->ij',self.mass,powers_s[n],optimize=True) for n in range(1,self.orders+1)]
        Qb=[None]+[np.einsum('p,pij->ij',self.mass,powers_q[n],optimize=True) for n in range(1,self.orders+1)]
        kernel=self.ridge*np.eye(12)
        cross=np.zeros((128,12))
        for n in range(1,self.orders+1):
            kernel+=self.weights[n]*Qb[n]*np.outer(r[n],r[n])
            cross+=self.weights[n]*(self.H[n]@Sb[n])*r[n][None,:]
        kernel+=self.trace_weight*np.outer(r[2],r[2])
        cross+=self.trace_weight*np.outer(self.trace_target,r[2])
        L=np.linalg.solve(kernel,cross.T).T
        val=self.const.sum()+self.trace_weight*(self.trace_target@self.trace_target)-np.sum(L*cross)
        if detail:
            errors=[]
            for n in range(1,self.orders+1):
                B=L*r[n][None,:]
                errors.append(self.const[n]+self.weights[n]*(np.sum((B.T@B)*Qb[n])-2*np.sum((self.H[n].T@B)*Sb[n])))
            errors.append(self.trace_weight*np.linalg.norm(self.trace_target-L@r[2])**2)
            return val,v,t,L,np.array(errors)
        Rself=np.zeros_like(Q); Rcross=np.zeros_like(S); dt=np.zeros(12)
        LL=L.T@L
        for n in range(1,self.orders+1):
            B=L*r[n][None,:]
            BB=B.T@B; HB=self.H[n].T@B
            qprev=np.ones_like(Q) if n==1 else powers_q[n-1]
            sprev=np.ones_like(S) if n==1 else powers_s[n-1]
            Rself+=self.weights[n]*n*BB[None,:,:]*qprev
            Rcross+=self.weights[n]*n*HB[None,:,:]*sprev
            if n>=2:
                gr=2*(np.sum(LL*Qb[n]*r[n][None,:],axis=1)
                      -np.sum((self.H[n].T@L)*Sb[n],axis=0))
                dt+=self.weights[n]*gr*dr[n]
        dt+=2*self.trace_weight*((LL@r[2])-L.T@self.trace_target)*dr[2]
        VPT=np.einsum('jd,ped->pje',v,self.P,optimize=True)
        Rself*=self.mass[:,None,None]
        Rcross*=self.mass[:,None,None]
        dv=2*(np.einsum('pjk,pkd->jd',Rself,VPT,optimize=True)
                            -np.einsum('pij,pid->jd',Rcross,self.E,optimize=True))
        du=(dv-np.sum(dv*v,axis=1)[:,None]*v)/norms[:,None]
        self.calls+=1
        return val,np.r_[du.ravel(),dt]

    def initial(self,seed=0):
        M=self.H[1]@self.X
        E=M@np.einsum('p,pij->ij',self.mass,self.P,optimize=True)@M.T
        ev,U=np.linalg.eigh(E)
        v=U[:,-12:].T@M
        if seed:
            Q,_=np.linalg.qr(np.random.default_rng(seed).normal(size=(12,12)))
            v=Q@v
        v/=np.linalg.norm(v,axis=1)[:,None]
        # Orient generators using a contraction of the quadratic parameter tensor.
        S=np.einsum('pid,jd->pij',self.E,v,optimize=True)
        Q=np.einsum('jd,pde,ke->pjk',v,self.P,v,optimize=True)
        L=np.linalg.solve(np.einsum('p,pij->ij',self.mass,Q,optimize=True)+1e-9*np.eye(12),(self.H[1]@np.einsum('p,pij->ij',self.mass,S,optimize=True)).T).T
        c=np.sum((self.H[2].T@L)*np.einsum('p,pij->ij',self.mass,S*S,optimize=True),axis=0)
        v*=np.where(c<0,-1.,1.)[:,None]
        return np.r_[v.ravel(),np.full(12,1.5)]

    def export(self,z,path):
        val,v,t,L,errors=self.objective(z,detail=True)
        L=self.Si@L
        # Map canonical kernel directions back to linear combinations of the
        # source's standardized, centered layer-6 affine parameters.
        D=v@self.Xi
        C=D/self.gam[None,:]
        scale=self.gam/np.sqrt(self.Z['bn6_var']+1e-5)
        A=self.Z['conv6_w']*scale[:,None,None,None]
        b=scale*(self.Z['conv6_b']-self.Z['bn6_mean'])+self.bet
        cw=(C@A.reshape(128,-1)).reshape(12,128,7,1)
        cb=C@(b-self.bet)+t
        p=ndtr(t); phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        fw=L/p[None,:]
        oldt=self.bet/self.gam
        scalar=self.gam*np.exp(-oldt*oldt/2)/np.sqrt(2*np.pi)+self.bet*ndtr(oldt)
        fb=self.Z['fc1_b']+self.Fsource@scalar-fw@(phi+t*p)
        np.savez(path,conv6_w=cw.astype(np.float64),conv6_b=cb.astype(np.float64),
                 fc1_w=fw.astype(np.float64),fc1_b=fb.astype(np.float64))
        return val,errors,t
