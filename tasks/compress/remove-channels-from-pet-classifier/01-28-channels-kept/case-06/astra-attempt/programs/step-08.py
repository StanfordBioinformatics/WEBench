# WHY: Build alternative algebraic filter metrics and implement a shared multi-metric tensor factorization.
import numpy as np
from pathlib import Path
S=np.load("/work/source_weights.npz")
A=np.load("/work/folded.npz")["A"].reshape(128,128,7)
P=np.load("/work/tensor_setup.npz")
X0=P["X"]
def gram(M):
    G=M@M.T
    d=np.sqrt(np.diag(G))
    return G/d[:,None]/d[None,:]
def root(G):
    e,v=np.linalg.eigh((G+G.T)/2)
    return v*np.sqrt(np.maximum(e,1e-12))[None,:]
s5=S["bn5_gamma"]/np.sqrt(S["bn5_var"]+1e-5)
B=(S["conv5_w"][:,:,0,:]*s5[:,None,None]).reshape(128,-1)
C5=.75*np.eye(128)+.25*gram(B)
C5*=S["bn5_gamma"][:,None]*S["bn5_gamma"][None,:]
A1=np.einsum("ock,cd->odk",A,root(C5)).reshape(128,-1)
G0=X0@X0.T
G1=gram(A1)
pool=np.zeros((128,128,8))
for r in range(8):
    for k in range(7):
        if 0<=r-k+3<8:
            pool[:,:,r]+=A[:,:,k]/8
G2=.5*G0+.5*gram(pool.reshape(128,-1))
Xs=np.stack([X0,root(G1),root(G2)])
Bs=np.stack([np.linalg.solve(X0,X) for X in Xs])
np.savez("/work/multi_setup.npz",Xs=Xs,Bs=Bs,masses=np.array([.4,.3,.3]))
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from tensor_factor import TensorFactor,coeff,scalar_center

class MultiTensorFactor:
    def __init__(self,Xs,Bs,D,t,masses,k=28,M=12,nonlinear=.5,ridge=.001):
        self.Xs=Xs;self.Bs=Bs;self.D=D;self.t=t;self.masses=masses
        self.k=k;self.M=M;self.ridge=ridge
        self.weights=np.ones(M);self.weights[1:]=nonlinear
        self.q,_=coeff(t,M)
        self.base=0.
        for mass,X in zip(masses,Xs):
            G=X@X.T;K=np.zeros_like(G)
            for m in range(1,M+1):
                K+=self.weights[m-1]*np.outer(self.q[m-1],self.q[m-1])*G**m
            self.base+=mass*np.sum((D.T@D)*K)
        self.init_tf=TensorFactor(Xs[0],D,t,k,M,nonlinear,ridge)
    def evaluate(self,z,details=False):
        d=self.Xs.shape[2];k=self.k
        V=z[:k*d].reshape(k,d)
        norms=np.linalg.norm(V,axis=1,keepdims=True);C=V/norms
        beta=z[k*d:]
        Kst=np.zeros((len(self.t),k));Ktt=np.zeros((k,k))
        cache=[];mean=np.zeros(k)
        for mass,X,B in zip(self.masses,self.Xs,self.Bs):
            local=C@B
            n=np.linalg.norm(local,axis=1)
            u=local/n[:,None]
            t=beta/n
            q,dq=coeff(t,self.M)
            aq=q*n[None,:];nq=q-dq*t[None,:]
            P=X@u.T;Q=u@u.T
            KS=np.zeros_like(P);KT=np.zeros_like(Q)
            ds=np.zeros_like(P);dt=np.zeros_like(Q)
            bs=np.zeros_like(P);bt=np.zeros_like(Q)
            ns=np.zeros_like(P);nt=np.zeros_like(Q)
            for m in range(1,self.M+1):
                a=self.q[m-1];v=aq[m-1]
                db=dq[m-1];dn=nq[m-1];w=self.weights[m-1]
                pp=P**m;qq=Q**m
                KS+=w*a[:,None]*v[None,:]*pp
                KT+=w*v[:,None]*v[None,:]*qq
                ds+=w*m*a[:,None]*v[None,:]*P**(m-1)
                dt+=w*m*v[:,None]*v[None,:]*Q**(m-1)
                bs+=w*a[:,None]*db[None,:]*pp
                bt+=w*v[:,None]*db[None,:]*qq
                ns+=w*a[:,None]*dn[None,:]*pp
                nt+=w*v[:,None]*dn[None,:]*qq
            m0=n*scalar_center(t)
            mean+=mass*m0
            Kst+=mass*KS
            Ktt+=mass*(KT+np.outer(m0,m0))
            cache.append((mass,X,B,u,n,t,ds,dt,bs,bt,ns,nt,m0))
        Ktt-=np.outer(mean,mean)
        OutB=self.D@Kst
        E=np.linalg.solve(Ktt+self.ridge*np.eye(k),OutB.T).T
        value=self.base-np.sum(OutB*E)
        H=self.D.T@E;J=E.T@E
        gc=np.zeros_like(C);gb=np.zeros_like(beta)
        for mass,X,B,u,n,t,ds,dt,bs,bt,ns,nt,m0 in cache:
            gu=-2*(H*ds).T@X+2*(J*dt)@u
            gt=-2*np.sum(H*bs,axis=0)+2*np.sum(J*bt,axis=0)
            gn=-2*np.sum(H*ns,axis=0)+2*np.sum(J*nt,axis=0)
            gm=2*J@(m0-mean)
            gt+=gm*ndtr(t)
            gn+=gm*np.exp(-t*t/2)/np.sqrt(2*np.pi)
            gl=(gu-u*np.sum(gu*u,axis=1,keepdims=True))/n[:,None]+gn[:,None]*u
            gc+=mass*gl@B.T
            gb+=mass*gt
        gv=(gc-C*np.sum(gc*C,axis=1,keepdims=True))/norms
        gradient=np.r_[gv.ravel(),gb]
        if details:
            return value,C,beta,E,dict(base=self.base,mean=mean,
                local_norms=np.array([c[4] for c in cache]),
                ridge_cost=self.ridge*np.sum(E*E))
        return value,gradient
    def optimize(self,seed=0,maxiter=650,z0=None):
        if z0 is None:z0=self.init_tf.init(seed)
        d=self.Xs.shape[2]
        return minimize(self.evaluate,z0,jac=True,method="L-BFGS-B",
            bounds=[(None,None)]*(self.k*d)+[(-.65,.8)]*self.k,
            options=dict(maxiter=maxiter,ftol=2e-10,gtol=2e-6,maxcor=20))
'''
Path("/work/multi_tensor.py").write_text(code)
exec(code)
L=np.load("/work/downstream_metric.npz")["L"]
tf=MultiTensorFactor(Xs,Bs,L@P["D"],P["t"],np.array([.4,.3,.3]))
z=np.load("/work/tensor_downstream.npz")["z"]
val,gr=tf.evaluate(z)
for i in [12,517,2095,3584,3590,3609]:
    ep=1e-5;zp=z.copy();zm=z.copy();zp[i]+=ep;zm[i]-=ep
    num=(tf.evaluate(zp)[0]-tf.evaluate(zm)[0])/(2*ep)
    print("derivative",i,gr[i],num)
_,_,_,_,d=tf.evaluate(z,True)
print("Initial multimetric objective fraction",val/d["base"])
print("Candidate norm ranges in the three metrics",
      [(v.min(),np.median(v),v.max()) for v in d["local_norms"]])
