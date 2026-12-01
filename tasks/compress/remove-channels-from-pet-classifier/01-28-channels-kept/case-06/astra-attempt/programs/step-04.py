# WHY: Implement a weight-only low-rank tensor factorization and verify its analytic derivatives.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from scipy.cluster.vq import kmeans2

def coeff(t, M=12):
    t=np.asarray(t)
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    q=np.empty((M,len(t))); dq=np.empty_like(q)
    q[0]=ndtr(t); dq[0]=ph
    for m in range(2,M+1):
        q[m-1]=(-1.)**m*ph*eval_hermitenorm(m-2,t)/np.sqrt(factorial(m))
        dq[m-1]=(-1.)**(m+1)*ph*eval_hermitenorm(m-1,t)/np.sqrt(factorial(m))
    return q,dq

def scalar_center(t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)

class TensorFactor:
    def __init__(self,X,D,t,k=28,M=12,nonlinear=0.5,ridge=0.001):
        self.X=X; self.D=D; self.t=t; self.k=k; self.M=M
        self.ridge=ridge
        self.weights=np.ones(M);self.weights[1:]=nonlinear
        self.q,_=coeff(t,M)
        G=X@X.T
        K=np.zeros_like(G)
        for m in range(1,M+1):
            K+=self.weights[m-1]*np.outer(self.q[m-1],self.q[m-1])*G**m
        self.base=np.sum((D.T@D)*K)
        self.count=0
    def evaluate(self,z,details=False):
        d=self.X.shape[1];k=self.k
        V=z[:k*d].reshape(k,d)
        norms=np.linalg.norm(V,axis=1,keepdims=True)
        C=V/norms
        t=z[k*d:]
        q,dq=coeff(t,self.M)
        P=self.X@C.T
        Q=C@C.T
        Kst=np.zeros_like(P);Ktt=np.zeros_like(Q)
        dst=np.zeros_like(P);dtt=np.zeros_like(Q)
        tst=np.zeros_like(P);ttt=np.zeros_like(Q)
        for m in range(1,self.M+1):
            a=self.q[m-1]; v=q[m-1];dv=dq[m-1]
            w=self.weights[m-1]
            p=P**m;qq=Q**m
            Kst+=w*a[:,None]*v[None,:]*p
            Ktt+=w*v[:,None]*v[None,:]*qq
            dst+=w*m*a[:,None]*v[None,:]*P**(m-1)
            dtt+=w*m*v[:,None]*v[None,:]*Q**(m-1)
            tst+=w*a[:,None]*dv[None,:]*p
            ttt+=w*v[:,None]*dv[None,:]*qq
        R=Ktt+self.ridge*np.eye(k)
        B=self.D@Kst
        E=np.linalg.solve(R,B.T).T
        value=self.base-np.sum(B*E)
        H=self.D.T@E;J=E.T@E
        gc=-2*(H*dst).T@self.X+2*(J*dtt)@C
        gt=-2*np.sum(H*tst,axis=0)+2*np.sum(J*ttt,axis=0)
        gv=(gc-C*np.sum(gc*C,axis=1,keepdims=True))/norms
        grad=np.r_[gv.ravel(),gt]
        self.count+=1
        if details:
            return value,C,t,E,{"base":self.base,"ridge_cost":self.ridge*np.sum(E*E)}
        return value,grad
    def init(self,seed=0):
        # Clustering weight rows is initialization, not example-based fitting.
        rng=np.random.default_rng(seed)
        X=self.X
        Dn=self.D.T/np.linalg.norm(self.D,axis=0)[:,None]
        features=np.c_[X,0.5*Dn]
        centers,labels=kmeans2(features,self.k,iter=60,minit="++",seed=rng)
        C=[];t=[]
        imp=np.linalg.norm(self.D,axis=0)
        for j in range(self.k):
            ids=np.where(labels==j)[0]
            if len(ids)==0:ids=np.array([rng.integers(len(X))])
            v=np.average(X[ids],axis=0,weights=imp[ids])
            C.append(v/np.linalg.norm(v))
            t.append(np.average(self.t[ids],weights=imp[ids]))
        return np.r_[np.asarray(C).ravel(),t]
    def optimize(self,seed=0,maxiter=600,z0=None):
        if z0 is None:z0=self.init(seed)
        d=self.X.shape[1]
        bounds=[(None,None)]*(self.k*d)+[(-0.65,0.8)]*self.k
        return minimize(self.evaluate,z0,jac=True,method="L-BFGS-B",
                        bounds=bounds,options=dict(maxiter=maxiter,ftol=2e-10,gtol=2e-6,maxcor=20))
'''
Path("/work/tensor_factor.py").write_text(code)
exec(code)
D0=np.load("/work/folded.npz")
S=np.load("/work/source_weights.npz")
A=D0["A"];F=D0["F"]
norm=np.linalg.norm(A,axis=1)
U=A/norm[:,None]
# Orthonormal coordinates for incoming weight rows.
q,s,vh=np.linalg.svd(U,full_matrices=False)
X=q*s[None,:]
gamma=np.asarray(S["bn6_gamma"],float)
beta=np.asarray(S["bn6_beta"],float)
D=F*gamma[None,:]
t=beta/gamma
np.savez("/work/tensor_setup.npz",X=X,D=D,t=t,U=U,norm=norm)
tf=TensorFactor(X,D,t)
z=tf.init(1)
value,grad=tf.evaluate(z)
rng=np.random.default_rng(4)
for i in rng.choice(len(z),8,replace=False):
    eps=1e-5
    zp=z.copy();zm=z.copy();zp[i]+=eps;zm[i]-=eps
    num=(tf.evaluate(zp)[0]-tf.evaluate(zm)[0])/(2*eps)
    print("derivative",int(i),grad[i],num)
print("Initial tensor objective",value,"target tensor energy",tf.base,
      "fraction",value/tf.base)
