# WHY: Create reusable weight-algebra utilities and normalization scales derived from folded biases.
# All operations are tensor contractions, scalar formulas, or weight-only decompositions.
from pathlib import Path
Path("/work/weight_algebra.py").write_text(r'''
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
''')

import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
B=np.load("/work/weight_centering.npz")
save={k:B[k] for k in B.files}
C=.85*np.ones((3,3))+.15*np.eye(3)
rho=np.array([.88,.88])
sig1=sigma_from_mean(B["beta1"],B["m1"])
raw=gram(W["conv1_w"],C,rho)
C*=np.median(sig1**2/np.diag(raw))
save["C0"]=C; save["rho0"]=rho
for i in range(1,7):
    K=full4(W,True) if i==4 else W[f"conv{i}_w"]
    co=coords(K,2 if i==3 else 1)
    V=gram(K,C,rho,co)
    mu=B[f"beta{i}"].copy()
    if i==4: mu+=B["m3"]
    if i in [1,2,5]:
        sig=sigma_from_mean(mu,B[f"m{i}"])
    elif i==3:
        r=np.mean([np.trace(gram(K,C,rho,co,(dy,dx)))/np.trace(V)
                   for dy,dx in [(1,0),(0,1)]])
        r=float(np.clip(r,.15,.85))
        shift=1.029375*np.sqrt(1-r)
        shrink=np.sqrt(r+(1-r)*.491715)
        sig=[]
        for z,m in zip(mu,B["m3"]):
            def fun(s):
                a=z+shift*s; t=a/(shrink*s)
                return shrink*s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+a*ndtr(t)-m
            sig.append(brentq(fun,1e-5,50))
        sig=np.array(sig)
        save["sigma3_unpooled"]=sig
        save["pool_correlation"]=np.array(r)
        mu=mu+shift*sig
        sig=shrink*sig
    elif i==4:
        sig=sigma_from_mean(mu,B["m4"])
        # Prevent an uncertain, nearly active inequality from eliminating an entire direction.
        sig=np.maximum(sig,.15*np.sqrt(np.diag(V)))
    else:
        sig=np.sqrt(np.maximum(np.diag(V),1e-12))
    V=rescale_cov(V,sig)
    m,Cnew,p=relu_mom(mu,V)
    if i<=5: m=B[f"m{i}"]
    rout=[]
    step=2 if i in [1,2,3] else 1
    for sh in [(step,0),(0,step)]:
        T=gram(K,C,rho,co,sh)
        rawV=gram(K,C,rho,co)
        scale=sig/np.sqrt(np.maximum(np.diag(rawV),1e-12))
        T=scale[:,None]*T*scale[None,:]
        ph=np.exp(-.5*(mu/sig)**2)/np.sqrt(2*np.pi)
        Z=p[:,None]*T*p[None,:]+.5*(ph/sig)[:,None]*T*T*(ph/sig)[None,:]
        rout.append(float(np.clip(np.trace(Z)/np.trace(Cnew),.25,.9)))
    save[f"mu{i}"]=mu; save[f"sigma{i}"]=sig; save[f"C{i}"]=Cnew
    save[f"V{i}"]=V; save[f"p{i}"]=p; save[f"e{i}"]=m-p*mu
    save[f"m{i}"]=m; save[f"rho{i}"]=np.array(rout)
    print("layer",i,"sigma",np.round([sig.min(),sig.mean(),sig.max()],3),
          "slopes",np.round([p.min(),p.mean(),p.max()],3),"rho",np.round(rout,3))
    C=Cnew;rho=np.array(rout)
print("input metric covariance",save["C0"])
print("final rectified mean scale",np.round([save["m6"].min(),save["m6"].mean(),save["m6"].max()],3))
np.savez("/work/folding_scales.npz",**save)
