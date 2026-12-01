
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve

def coeff(t,P):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    al=np.empty((P,len(t))); der=np.empty_like(al)
    al[0]=ndtr(t); der[0]=phi
    for p in range(2,P+1):
        al[p-1]=phi*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
        der[p-1]=phi*eval_hermitenorm(p-1,-t)/np.sqrt(factorial(p))
    return al,der

class TensorFactor:
    def __init__(self,R,D,t,d=48,P=8,pweights=None,ridge=1e-7):
        self.R=R; self.D=D; self.t=t; self.P=P; self.d=d; self.ridge=ridge
        self.pweights=np.ones(P) if pweights is None else np.asarray(pweights)
        ev,U=np.linalg.eigh(R)
        ix=np.argsort(ev)[::-1][:d]
        self.ev=ev[ix]; self.E=U[:,ix]
        self.U=self.E*np.sqrt(self.ev)[None,:]
        self.invU=(self.E/np.sqrt(self.ev)[None,:]).T
        al,_=coeff(t,P)
        self.Sp=np.asarray([D*al[p][None,:] for p in range(P)])
        self.source_parts=np.array([np.sum((self.Sp[p].T@self.Sp[p])*(R**(p+1))) for p in range(P)])
        self.constant=self.source_parts@self.pweights
        self.T1=self.Sp[0]@self.U

    def fun(self,x,details=False):
        k=12; d=self.d
        raw=x[:k*d].reshape(k,d)
        norms=np.linalg.norm(raw,axis=1)
        V=raw/norms[:,None]
        t=x[k*d:]
        al,der=coeff(t,self.P)
        sc=self.U@V.T
        cc=V@V.T
        T=np.zeros((self.D.shape[0],k))
        K=np.zeros((k,k))
        scp=np.ones_like(sc); ccp=np.ones_like(cc)
        pp=[]
        for p in range(self.P):
            scp=scp*sc; ccp=ccp*cc
            tmp=self.Sp[p]@scp
            T+=self.pweights[p]*tmp*al[p][None,:]
            K+=self.pweights[p]*ccp*np.outer(al[p],al[p])
            pp.append((scp.copy(),ccp.copy(),tmp))
        chol=cho_factor(K+self.ridge*np.eye(k),lower=True,check_finite=False)
        C=cho_solve(chol,T.T,check_finite=False).T
        loss=self.constant-np.sum(C*T)
        CC=C.T@C
        dsc=np.zeros_like(sc); dcc=np.zeros_like(cc); dt=np.zeros(k)
        prevsc=np.ones_like(sc); prevcc=np.ones_like(cc)
        parts=[]
        for p in range(self.P):
            scp,ccp,tmp=pp[p]
            z=self.Sp[p].T@C
            wp=self.pweights[p]
            dsc+=-2*wp*(p+1)*prevsc*z*al[p][None,:]
            dcc+=wp*(p+1)*prevcc*CC*np.outer(al[p],al[p])
            da=2*wp*(np.sum(CC*ccp*al[p][None,:],axis=1)-np.sum(C*tmp,axis=0))
            dt+=da*der[p]
            parts.append(self.source_parts[p]+np.sum(CC*ccp*np.outer(al[p],al[p]))-2*np.sum(C*tmp*al[p][None,:]))
            prevsc=scp; prevcc=ccp
        dV=dsc.T@self.U+2*dcc@V
        draw=(dV-V*np.sum(dV*V,axis=1)[:,None])/norms[:,None]
        grad=np.r_[draw.ravel(),dt]
        if details:
            return loss,V,t,C,np.array(parts)
        return loss,grad

def build_arrays(obj,x,H,e,gamma,beta,A,a,q):
    loss,V,t,C,parts=obj.fun(x,True)
    C=C/q[:,None]
    L=V@obj.invU
    Fnew=L@H
    bnew=L@e+t
    ts=beta/gamma
    mu=gamma*(np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts))
    muc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    anew=a+A@mu-C@muc
    return dict(conv6_w=Fnew.reshape(12,128,7,1).astype(np.float64),
                conv6_b=bnew.astype(np.float64),
                fc1_w=C.astype(np.float64),fc1_b=anew.astype(np.float64))
