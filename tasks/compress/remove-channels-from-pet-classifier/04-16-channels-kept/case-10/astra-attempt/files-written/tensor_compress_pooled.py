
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
order_weights=np.load('/work/pooling_tensor_weights.npy')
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
        scale=order_weights[mi]
        losses.append(scale*loss)
        gv=2*scale*(V@kb-O@ks)
        gC+=gv*c
        gt+=np.sum(gv*C,axis=0)*dc
        gB+=2*scale*m*((G*Kbb**(m-1))@B-(X*Ksb.T**(m-1))@U)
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
