
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq, nnls
from scipy.linalg import eigh

def relu_mom(mu, V):
    s=np.sqrt(np.maximum(np.diag(V),1e-12))
    t=mu/s
    p=ndtr(t); ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    m=s*ph+mu*p
    var=np.maximum((mu*mu+s*s)*p+mu*s*ph-m*m,1e-12)
    C=p[:,None]*V*p[None,:]+.5*(ph/s)[:,None]*V*V*(ph/s)[None,:]
    C+=np.diag(np.maximum(var-np.diag(C),0))
    return m,C,p

def sigma_from_mean(mu,m):
    def rm(z,s):
        t=z/s
        return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+z*ndtr(t)
    out=[]
    for z,a in zip(mu,m):
        if a<=max(z,0)+1e-8: out.append(.03)
        else: out.append(brentq(lambda s:rm(z,s)-a,1e-7,50))
    return np.array(out)

def full4(W,identity=False):
    K=np.zeros((96,96,3,3))
    for g in range(4):
        K[24*g:24*(g+1),24*g:24*(g+1)]=W["conv4_w"][24*g:24*(g+1)]
    if identity: K[:,:,1,1]+=np.eye(96)
    return K

def coords(K,dil=1):
    return np.array([(dil*(y-K.shape[2]//2),dil*(x-K.shape[3]//2))
                     for y in range(K.shape[2]) for x in range(K.shape[3])])

def spatial_metric(co,rho,shift=(0,0)):
    d=co[:,None,:]-co[None,:,:]+np.array(shift)
    return rho[0]**np.abs(d[:,:,0])*rho[1]**np.abs(d[:,:,1])

def gram(K,C,rho,co=None,shift=(0,0)):
    if co is None: co=coords(K)
    F=K.reshape(K.shape[0],K.shape[1],-1)
    R=spatial_metric(co,rho,shift)
    return np.einsum("ois,ij,su,pju->op",F,C,R,F,optimize=True)

def rescale_cov(V,s):
    t=s/np.sqrt(np.maximum(np.diag(V),1e-12))
    return t[:,None]*V*t[None,:]

def avgkernel(K,n,step=1,dil=1):
    co=coords(K,dil)
    centers=np.arange((n+step-1)//step)*step
    f=np.array([np.mean((centers+dy>=0)&(centers+dy<n))*
                np.mean((centers+dx>=0)&(centers+dx<n)) for dy,dx in co])
    return np.einsum("ois,s->oi",K.reshape(K.shape[0],K.shape[1],-1),f)

def sqrt_psd(C):
    s,U=eigh((C+C.T)/2)
    return (U*np.sqrt(np.maximum(s,1e-10)))@U.T

def features(K,C,rho,mu=None):
    F=K.reshape(K.shape[0],K.shape[1],-1)
    A=np.einsum("ois,ij,st->ojt",F,sqrt_psd(C),
                sqrt_psd(spatial_metric(coords(K),rho)),optimize=True).reshape(len(F),-1)
    if mu is not None:
        A=np.column_stack([A,mu])
    return A

def nonnegative_dictionary(A,k,importance=None):
    # Greedy positive row dictionary, scored only by reconstruction of weight rows.
    n=len(A)
    if importance is None: importance=np.ones(n)
    imp=np.asarray(importance); imp=imp/max(imp.mean(),1e-12)
    selected=[]
    R=A.copy()
    an=np.sum(A*A,axis=1)+1e-20
    D=np.empty((n,0))
    for it in range(k):
        dot=np.maximum(R@A.T,0)
        score=np.sum(imp[:,None]*dot*dot,axis=0)/an
        score[selected]=-np.inf
        j=int(np.argmax(score))
        selected.append(j)
        B=A[selected]
        # Gram-equivalent NNLS is a weight-tensor least-squares problem.
        G=B@B.T
        ev,U=eigh((G+G.T)/2)
        reg=1e-9*max(float(np.trace(G)/len(G)),1e-12)
        L=(U*np.sqrt(np.maximum(ev,0)+reg))@U.T
        Q=(U*(1/np.sqrt(np.maximum(ev,0)+reg)))@U.T
        targets=(A@B.T)@Q
        D=np.stack([nnls(L,targets[i],maxiter=20*k+100)[0] for i in range(n)])
        D[selected]=np.eye(len(selected))
        R=A-D@B
    error=np.sum(imp[:,None]*R*R)/np.sum(imp[:,None]*A*A)
    return np.array(selected),D,float(error)

def backward(U,K):
    # Adjoint contraction of a coefficient tensor with convolution WEIGHTS.
    # U is a matrix of coefficients, never an image or an activation.
    a,o,h,w=U.shape
    out=np.zeros((a,K.shape[1],h,w))
    kh,kw=K.shape[-2:]
    for ky in range(kh):
        dy=ky-kh//2
        yo0=max(0,-dy); yo1=min(h,h-dy)
        yi0=yo0+dy; yi1=yo1+dy
        for kx in range(kw):
            dx=kx-kw//2
            xo0=max(0,-dx); xo1=min(w,w-dx)
            xi0=xo0+dx; xi1=xo1+dx
            B=U[:,:,yo0:yo1,xo0:xo1]
            Z=np.einsum("aoyx,oi->aiyx",B,K[:,:,ky,kx],optimize=True)
            out[:,:,yi0:yi1,xi0:xi1]+=Z
    return out


def geometry_features(A,linear=1.,quadratic=.5,norm=.25):
    # Gram matrix of: linear weight rows, normalized row outer-products, and row norms.
    G=A@A.T
    n=np.sqrt(np.maximum(np.diag(G),1e-20))
    H=linear*G+quadratic*(G*G)/(n[:,None]*n[None,:])+norm*n[:,None]*n[None,:]
    return sqrt_psd(H)


def task_order(A,Gq,k,ridge=.01):
    Z=A.T@Gq@A
    V=A.copy()
    order=[]
    reg=ridge*np.mean(np.sum(A*A,axis=1))
    for it in range(k):
        n=np.sum(V*V,axis=1)
        score=np.einsum("if,fg,ig->i",V,Z,V,optimize=True)/(n+reg)
        score[order]=-np.inf
        score[n<1e-18]=-np.inf
        j=int(np.argmax(score));order.append(j)
        u=V[j]/np.sqrt(n[j])
        V-=np.outer(V@u,u)
    return np.array(order)

def signed_tensor_decoder(A,sel,ridge=.01):
    F=A[sel]
    G=F@F.T
    reg=ridge*np.mean(np.diag(G))
    return (A@F.T)@np.linalg.inv(G+reg*np.eye(len(sel)))
