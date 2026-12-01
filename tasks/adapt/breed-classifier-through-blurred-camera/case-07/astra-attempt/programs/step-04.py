# WHY: Build reusable, boundary-aware Gram matrices of kernel operators.
# These are algebraic products of weights, blur matrices, and an analytic
# multiscale covariance prior—not evaluations on specific inputs.
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import solve

def reflect_index(i,n):
    i=np.asarray(i)%(2*n-2)
    return np.where(i<n,i,2*n-2-i)

def blur_matrix(n,taps):
    B=np.zeros((n,n))
    r=len(taps)//2
    for j in range(n):
        for k,v in enumerate(taps):
            B[j,reflect_index(j+k-r,n)]+=v
    return B

def shifts(n,k,stride):
    S=np.zeros((k,(n+stride-1)//stride,n))
    for a in range(k):
        for j in range(S.shape[1]):
            q=stride*j+a-k//2
            if 0<=q<n: S[a,j,q]=1
    return S

def inner(A,C,D):
    return np.einsum("api,ij,bpj->ab",A,C,D,optimize=True)/A.shape[1]

def sum_preserving_solve(R,T):
    n=R.shape[-1]
    u=np.ones((n,1))
    block=np.block([[.5*(R+R.T),u],[u.T,np.zeros((1,1))]])
    return solve(block,np.vstack([T,u.T]),assume_a="sym")[:n]

def prior(n,alpha=.5):
    scales=np.array([.5,1,2,4,8,16,32,64.])
    weights=scales**alpha
    weights/=weights.sum()
    d=np.arange(n)[:,None]-np.arange(n)[None,:]
    return [(a,np.exp(-d*d/(2*s*s))) for s,a in zip(scales,weights)]

def first_matrices(B,G,alpha=.5):
    n=len(B)
    Y,X=shifts(n,3,2),shifts(n,5,2)
    AY,AX=Y@B,X@B
    DY,DX=Y@G,X@G
    R=np.zeros((15,15)); T=R.copy(); Q=R.copy()
    for a,C in prior(n,alpha):
        R+=a*np.kron(inner(AY,C,AY),inner(AX,C,AX))
        T+=a*np.kron(inner(AY,C,DY),inner(AX,C,DX))
        Q+=a*np.kron(inner(DY,C,DY),inner(DX,C,DX))
    return R,T,Q

def path_grams(B,wnew,wold,alpha=.5):
    # Each basis is a composition of two strided kernel shifts.
    n=len(B)
    Y1,X1=shifts(n,3,2),shifts(n,5,2)
    Y2,X2=shifts(n//2,5,2),shifts(n//2,3,2)
    Y=np.einsum("pij,ajk->paik",Y2,Y1).reshape(15,n//4,n)
    X=np.einsum("qij,bjk->qbik",X2,X1).reshape(15,n//4,n)
    AY,AX=Y@B,X@B
    R=np.zeros((len(wold),5,3,5,3)); T=R.copy(); Q=R.copy()
    # Fixed colour prior: 80% common RGB component, 20% independent colour.
    Ccol=.8*np.ones((3,3))+.2*np.eye(3)
    for a,C in prior(n,alpha):
        RY=inner(AY,C,AY).reshape(5,3,5,3)
        RX=inner(AX,C,AX).reshape(3,5,3,5)
        TY=inner(AY,C,Y).reshape(5,3,5,3)
        TX=inner(AX,C,X).reshape(3,5,3,5)
        QY=inner(Y,C,Y).reshape(5,3,5,3)
        QX=inner(X,C,X).reshape(3,5,3,5)
        expr="icab,idef,cd,pare,qbsf->ipqrs"
        R+=a*np.einsum(expr,wnew,wnew,Ccol,RY,RX,optimize=True)
        T+=a*np.einsum(expr,wnew,wold,Ccol,TY,TX,optimize=True)
        Q+=a*np.einsum(expr,wold,wold,Ccol,QY,QX,optimize=True)
    return R.reshape(-1,15,15),T.reshape(-1,15,15),Q.reshape(-1,15,15)

def kernel_energy(w,M):
    return np.einsum("oiu,iuv,oiv->",w,M,w)

def residual_taps(b,fraction):
    if fraction==0: return np.array([1.])
    if fraction==1: return b
    t=np.arange(-5,6)
    v=np.sum(b*t*t)*fraction
    g=np.exp(-t*t/(2*v))
    return g/g.sum()
'''
Path("/work/kernel_design.py").write_text(code)
print("Saved boundary-aware kernel-operator algebra to /work/kernel_design.py")
