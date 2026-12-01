# WHY: Implement a weight-only factorization of filter moment tensors, with an analytic gradient.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.special import ndtr, gammaln
from scipy.linalg import eigh, solve
from scipy.optimize import minimize

N=24
orders=np.arange(1,N+1)
den=np.exp(.5*gammaln(orders+1))
def coeff(t):
    t=np.asarray(t)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    a=np.zeros((len(t),N)); da=a.copy()
    a[:,0]=ndtr(t); da[:,0]=phi
    H=[np.ones_like(t),-t]
    for j in range(2,N):
        H.append(-t*H[-1]-(j-1)*H[-2])
    for n in range(2,N+1):
        a[:,n-1]=phi*H[n-2]/den[n-1]
        da[:,n-1]=phi*H[n-1]/den[n-1]
    return a,da,phi+t*ndtr(t),phi,ndtr(t)

def gram_from_coeff(R,d):
    K=np.zeros_like(R); power=np.ones_like(R)
    for n in range(N):
        power*=R
        K+=np.outer(d[:,n],d[:,n])*power
    return K

class TensorCompression:
    def __init__(self):
        self.D=np.load('/work/source_weights.npz')
        f=np.load('/work/folded.npz')
        self.F=f['f']; self.b=f['b']
        self.A=self.D['fc1_w'].astype(float)
        self.gamma=np.abs(self.D['bn6_gamma'].astype(float))
        self.beta=self.D['bn6_beta'].astype(float)
        us,_,ms,_,_=coeff(self.beta/self.gamma)
        self.ds=us*self.gamma[:,None]
        self.us=us
        self.ms=self.gamma*ms
        T=self.F.reshape(128,128,7)
        F5=self.D['conv5_w'].astype(float).reshape(128,-1)
        Q5=F5/np.linalg.norm(F5,axis=1,keepdims=True)
        g5=np.abs(self.D['bn5_gamma'].astype(float))
        u5,*_=coeff(self.D['bn5_beta']/g5)
        C5=gram_from_coeff(np.clip(Q5@Q5.T,-1,1),u5*g5[:,None])
        tap=np.einsum('ick,icl->kl',T,T)
        tap/=np.sqrt(np.diag(tap)[:,None]*np.diag(tap)[None,:])
        spatial=.5*np.eye(7)+.5*tap
        raw=[self.F@self.F.T,
             np.einsum('ick,cd,jdk->ij',T,C5,T,optimize=True),
             np.einsum('ick,cd,kl,jdl->ij',T,C5,spatial,T,optimize=True)]
        self.S=[]
        for G in raw:
            scale=self.gamma/np.sqrt(np.diag(G))
            self.S.append(G*scale[:,None]*scale[None,:])
        self.weights=np.array([.25,.5,.25])
        Sav=sum(w*s for w,s in zip(self.weights,self.S))
        ev,U=eigh(Sav)
        assert ev.min()>0
        self.X=U*np.sqrt(ev)[None,:]
        self.invX=(U/np.sqrt(ev)[None,:]).T
        self.Q=self.X/self.gamma[:,None]
        f2=self.D['fc2_w'].astype(float)
        P=f2.T@f2
        P=P+np.diag(np.diag(P))
        P=P/(np.trace(P)/128)
        self.P=.5*np.eye(128)+.5*P
        self.Kss=np.zeros((128,128))
        for w,S in zip(self.weights,self.S):
            R=S/self.gamma[:,None]/self.gamma[None,:]
            self.Kss+=w*gram_from_coeff(np.clip(R,-1,1),self.ds)
        self.constant=np.sum((self.A.T@self.P@self.A)*self.Kss)
        self.ridge=1e-5
        self.calls=0

    def decode(self,x):
        raw=x[:24*128].reshape(24,128)
        norms=np.linalg.norm(raw,axis=1,keepdims=True)
        V=raw/norms
        C=V@self.invX
        beta=x[24*128:]
        return C,beta,V,norms

    def evaluate(self,x,gradient=True,details=False):
        C,beta,V,norms=self.decode(x)
        Kcc=np.zeros((24,24)); Kcs=np.zeros((24,128))
        caches=[]; means=[]
        for weight,S in zip(self.weights,self.S):
            CS=C@S
            cov=CS@C.T
            sig=np.sqrt(np.maximum(np.diag(cov),1e-16))
            t=beta/sig
            a,da,m,phi,Phi=coeff(t)
            dc=a*sig[:,None]
            Rcc=np.clip(cov/sig[:,None]/sig[None,:],-1,1)
            Rcs=np.clip(CS/sig[:,None]/self.gamma[None,:],-1,1)
            pcc=np.ones_like(Rcc); pcs=np.ones_like(Rcs)
            kc=np.zeros_like(Rcc); ks=np.zeros_like(Rcs)
            # Derivatives with covariance, std, and bias treated as independent.
            kc_cov=np.zeros_like(Rcc); ks_cov=np.zeros_like(Rcs)
            kc_sig=np.zeros_like(Rcc); ks_sig=np.zeros_like(Rcs)
            kc_b=np.zeros_like(Rcc); ks_b=np.zeros_like(Rcs)
            for j in range(N):
                n=j+1
                kc_cov+=n*np.outer(a[:,j],a[:,j])*pcc
                ks_cov+=n*np.outer(a[:,j],self.us[:,j])*pcs
                pcc=pcc*Rcc; pcs=pcs*Rcs
                kc+=np.outer(dc[:,j],dc[:,j])*pcc
                ks+=np.outer(dc[:,j],self.ds[:,j])*pcs
                z=(1-n)*a[:,j]-t*da[:,j]
                kc_sig+=np.outer(z,dc[:,j])*pcc
                ks_sig+=np.outer(z,self.ds[:,j])*pcs
                kc_b+=np.outer(da[:,j],dc[:,j])*pcc
                ks_b+=np.outer(da[:,j],self.ds[:,j])*pcs
            Kcc+=weight*kc; Kcs+=weight*ks
            means.append(sig*m)
            caches.append((weight,S,CS,sig,kc_cov,ks_cov,kc_sig,ks_sig,kc_b,ks_b,phi,Phi))
        mean=sum(w*m for w,m in zip(self.weights,means))
        for w,m in zip(self.weights,means):
            delta=m-mean
            Kcc+=w*np.outer(delta,delta)
        Kcc+=self.ridge*np.eye(24)
        B=solve(Kcc,Kcs@self.A.T,assume_a='pos').T
        H=B.T@self.P@B
        J=B.T@self.P@self.A
        loss=self.constant-np.sum(J*Kcs)
        if details:
            return dict(loss=loss/self.constant,C=C,beta=beta,B=B,mean=mean,
                        const=self.constant,condition=np.linalg.cond(Kcc),
                        coeff_norm=np.linalg.norm(C),fc_norm=np.linalg.norm(B))
        gradC=np.zeros_like(C); gradb=np.zeros_like(beta)
        for m,cache in zip(means,caches):
            weight,S,CS,sig,kc_cov,ks_cov,kc_sig,ks_sig,kc_b,ks_b,phi,Phi=cache
            gradC+=weight*(2*(H*kc_cov)@CS-2*(J*ks_cov)@S)
            gs=2*np.sum(H*kc_sig,axis=1)-2*np.sum(J*ks_sig,axis=1)
            gb=2*np.sum(H*kc_b,axis=1)-2*np.sum(J*ks_b,axis=1)
            gm=2*H@(m-mean)
            gs+=gm*phi
            gb+=gm*Phi
            gradC+=weight*(gs/sig)[:,None]*CS
            gradb+=weight*gb
        gradV=gradC@self.invX.T
        gradraw=(gradV-np.sum(gradV*V,axis=1,keepdims=True)*V)/norms
        grad=np.concatenate([gradraw.ravel(),gradb])/self.constant
        self.calls+=1
        return loss/self.constant,grad

    def initialize(self,seed=0,kind='cluster'):
        rng=np.random.default_rng(seed)
        q=self.Q
        importance=np.sqrt(np.diag(self.A.T@self.P@self.A))*self.gamma
        chosen=[int(rng.choice(128,p=importance/importance.sum()))]
        for _ in range(1,24):
            distance=np.maximum(0,1-np.max(q@q[chosen].T,axis=1))
            prob=importance*distance
            chosen.append(int(rng.choice(128,p=prob/prob.sum())))
        centers=q[chosen].copy()
        for _ in range(60):
            labels=np.argmax(q@centers.T,axis=1)
            old=centers.copy()
            for j in range(24):
                mask=labels==j
                if mask.any():
                    v=np.sum(q[mask]*importance[mask,None],axis=0)
                    centers[j]=v/np.linalg.norm(v)
            if np.linalg.norm(centers-old)<1e-8: break
        t=np.full(24,float(np.mean(self.beta/self.gamma)))
        if kind in ('paired','hybrid'):
            L=(self.A*self.ds[:,0][None,:])@q
            _,_,vh=np.linalg.svd(np.linalg.cholesky(self.P).T@L,full_matrices=False)
            if kind=='paired':
                centers=np.concatenate([vh[:12],-vh[:12]])
                t=np.zeros(24)
            else:
                centers[:12]=vh[:12]
                t[:12]=2.0
        return np.concatenate([centers.ravel(),t])

    def save(self,x,path):
        out=self.evaluate(x,details=True)
        C=out['C']; B=out['B']
        bias=C@(self.b-self.beta)+out['beta']
        fc_bias=self.D['fc1_b']+self.A@self.ms-B@out['mean']
        np.savez(path,
                 conv6_w=(C@self.F).reshape(24,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),
                 fc1_w=B.astype(np.float64),
                 fc1_b=fc_bias.astype(np.float64))
        return out
'''
open('/work/weight_compress.py','w').write(code)
import sys
sys.path.insert(0,'/work')
from weight_compress import TensorCompression
model=TensorCompression()
x=model.initialize(0)
value,gradient=model.evaluate(x)
rng=np.random.default_rng(123)
print('initial normalized weight-tensor residual',value,'constant',model.constant)
for j in range(5):
    direction=rng.standard_normal(x.size)
    direction/=np.linalg.norm(direction)
    h=1e-5
    numerical=(model.evaluate(x+h*direction)[0]-model.evaluate(x-h*direction)[0])/(2*h)
    analytic=gradient@direction
    print('gradient check',j,numerical,analytic,'absolute error',abs(numerical-analytic))
np.save('/work/tensor_init.npy',x)
