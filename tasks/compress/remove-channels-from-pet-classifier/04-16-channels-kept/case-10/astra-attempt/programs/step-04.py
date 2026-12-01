# WHY: Define a weight-only tensor-factorization objective and verify its analytic derivatives.
import numpy as np
from scipy.special import ndtr
from pathlib import Path
d=np.load("/work/folded.npz")
A,b,F,f=[d[k] for k in ["A","b","F","f"]]
gamma=np.abs(np.asarray(W["bn6_gamma"],dtype=np.float64))
beta=np.asarray(W["bn6_beta"],dtype=np.float64)
Z=A/np.linalg.norm(A,axis=1)[:,None]
ev,E=np.linalg.eigh(Z@Z.T)
U=E*np.sqrt(np.maximum(ev,1e-12))
F2=np.asarray(W["fc2_w"],dtype=np.float64)
J=F2.T@F2
J=(0.5*J+0.5*np.diag(np.diag(J)))/np.mean(np.diag(J))
je,jv=np.linalg.eigh(J)
root=(jv*np.sqrt(je))@jv.T
invroot=(jv/np.sqrt(je))@jv.T
S=root@(F*gamma)
np.savez("/work/tensor_source.npz", U=U,S=S,t=beta/gamma,root=root,invroot=invroot,
         A=A,b=b,F=F,f=f,gamma=gamma,beta=beta)
code=r'''
import numpy as np
from scipy.special import ndtr
d=np.load("/work/tensor_source.npz")
U,S,ts=[d[k] for k in ["U","S","t"]]
k=16
def coefficients(t):
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.array([ndtr(t),ph/np.sqrt(2),-t*ph/np.sqrt(6),(t*t-1)*ph/np.sqrt(24)])
    dc=np.array([ph,-t*ph/np.sqrt(2),(t*t-1)*ph/np.sqrt(6),(3*t-t**3)*ph/np.sqrt(24)])
    return c,dc
cs,_=coefficients(ts)
Os=[S*cm for cm in cs]
Kss=U@U.T
const=np.array([np.sum((o.T@o)*Kss**m) for m,o in enumerate(Os,1)])
target1=Os[0]@U
def unpack(x):
    P=x[:k*128].reshape(k,128)
    n=np.sqrt(np.sum(P*P,axis=1))
    B=P/n[:,None]
    C=x[k*128:2*k*128].reshape(128,k)
    t=x[2*k*128:]
    return P,n,B,C,t
def objective(x, details=False):
    P,n,B,C,t=unpack(x)
    cb,dcb=coefficients(t)
    Kbb=B@B.T
    Ksb=U@B.T
    gB=np.zeros_like(B); gC=np.zeros_like(C); gt=np.zeros_like(t)
    losses=[]
    for mi, (O,c,dc) in enumerate(zip(Os,cb,dcb)):
        m=mi+1
        V=C*c
        G=V.T@V
        X=V.T@O
        kb=Kbb**m
        ks=Ksb**m
        loss=const[mi]+np.sum(G*kb)-2*np.sum(X.T*ks)
        losses.append(loss)
        gv=2*(V@kb-O@ks)
        gC+=gv*c
        gt+=np.sum(gv*C,axis=0)*dc
        gB+=2*m*((G*Kbb**(m-1))@B-(X*Ksb.T**(m-1))@U)
    reg=1e-4
    val=sum(losses)+reg*np.sum(C*C)
    gC+=2*reg*C
    gP=(gB-B*np.sum(gB*B,axis=1)[:,None])/n[:,None]
    if details:
        return val,np.array(losses),np.array([np.linalg.norm(C),np.linalg.norm(B@B.T-np.eye(k))])
    return val,np.concatenate([gP.ravel(),gC.ravel(),gt])
def pack(B,C,t):
    return np.concatenate([B.ravel(),C.ravel(),np.asarray(t).ravel()])
def svd_start(t0):
    uu,ss,vv=np.linalg.svd(target1,full_matrices=False)
    B=vv[:k].copy()
    C=uu[:,:k]*ss[:k]
    orient=np.sum(C*(Os[1]@(U@B.T)**2),axis=0)
    signs=np.where(orient>=0,1.,-1.)
    B*=signs[:,None]
    C*=signs[None,:]
    t=np.full(k,t0)
    C/=coefficients(t)[0][0]
    return pack(B,C,t)
'''
Path("/work/tensor_compress.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import tensor_compress as tc
print("source tensor squared norms",tc.const)
x=tc.svd_start(1.0)
val,grad=tc.objective(x)
rng=np.random.default_rng(718)
direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
eps=1e-5
fd=(tc.objective(x+eps*direction)[0]-tc.objective(x-eps*direction)[0])/(2*eps)
print("gradient check",fd,np.dot(grad,direction))
print("initial tensor loss",tc.objective(x,True))
