# WHY: Define reusable, purely linear weight-operator calculations, including both layers' padding.
from pathlib import Path
Path("/work/weight_ops.py").write_text(r'''
import numpy as np
from scipy.linalg import solve

def camera_matrix(kernel,n):
    B=np.zeros((n,n))
    half=len(kernel)//2
    for i in range(n):
        for j,w in zip(range(-half,half+1),kernel):
            r=i+j
            while r<0 or r>=n:
                if r<0: r=-r
                if r>=n: r=2*n-2-r
            B[i,r]+=w
    return B

def gaussian_matrix(sigma,n=64):
    if sigma<1e-9: return np.eye(n)
    t=np.arange(-max(5,int(np.ceil(4*sigma))),max(5,int(np.ceil(4*sigma)))+1)
    k=np.exp(-.5*(t/sigma)**2);k/=k.sum()
    return camera_matrix(k,n)

def select(n,offsets,stride=2):
    m=(n+stride-1)//stride
    F=np.zeros((len(offsets),m,n))
    for a,off in enumerate(offsets):
        for i in range(m):
            j=stride*i+off
            if 0<=j<n: F[a,i,j]=1
    return F

def axgram(F,Q):
    return np.einsum("ain,nm,bim->ab",F,Q,F,optimize=True)/F.shape[1]

def first_grams(B,Ty,Tx,scales,sw,border=1):
    n=B.shape[0]
    Fy=select(n,range(-1,2)); Fx=select(n,range(-2,3))
    if border==0:
        Fy=Fy[:,16:17];Fx=Fx[:,16:17]
    d=np.arange(n)[:,None]-np.arange(n)[None,:]
    H=np.zeros((15,15)); G=H.copy(); J=H.copy()
    for s,a in zip(scales,sw):
        C=np.exp(-d*d/(2*s*s))
        H+=a*np.kron(axgram(Fy,B@C@B.T), axgram(Fx,B@C@B.T))
        G+=a*np.kron(axgram(Fy,B@C@Ty.T), axgram(Fx,B@C@Tx.T))
        J+=a*np.kron(axgram(Fy,Ty@C@Ty.T), axgram(Fx,Tx@C@Tx.T))
    return H,G,J

def dc_project(H,G):
    T=solve(H,G,assume_a="pos")
    v=solve(H,np.ones(H.shape[0]),assume_a="pos")
    T+=np.outer(v,(np.ones(H.shape[0])-T.sum(0)))/v.sum()
    return T

def spatial_products(k1,k2,color):
    a=k1.reshape(-1,3,15);b=k2.reshape(-1,3,15)
    return np.einsum("nci,cd,ndj->nij",a,color,b,optimize=True)

def energy(k,H,color):
    return np.einsum("nij,ij->n",spatial_products(k,k,color),H)

def second_grams(knew,kold,B,scales,sw,color):
    n=B.shape[0]
    Fh=select(n,range(-1,2)); Fw=select(n,range(-2,3))
    Eh=select(n//2,range(-2,3)); Ew=select(n//2,range(-1,2))
    # [second-layer offset, first-layer offset, second-layer position, input position]
    Ph=np.einsum("uij,ajn->uain",Eh,Fh,optimize=True)
    Pw=np.einsum("vij,bjn->vbin",Ew,Fw,optimize=True)
    pairs=[
        spatial_products(knew,knew,color).reshape(-1,3,5,3,5),
        spatial_products(knew,kold,color).reshape(-1,3,5,3,5),
        spatial_products(kold,kold,color).reshape(-1,3,5,3,5)]
    out=[np.zeros((len(knew),15,15)) for _ in range(3)]
    d=np.arange(n)[:,None]-np.arange(n)[None,:]
    for s,a in zip(scales,sw):
        C=np.exp(-d*d/(2*s*s))
        for qi,Q in enumerate([B@C@B.T,B@C,C]):
            Ah=np.einsum("uain,nm,vcim->uavc",Ph,Q,Ph,optimize=True)/Ph.shape[2]
            Aw=np.einsum("ubjn,nm,vdjm->ubvd",Pw,Q,Pw,optimize=True)/Pw.shape[2]
            out[qi]+=a*np.einsum("labcd,uasc,vbtd->luvst",pairs[qi],Ah,Aw,optimize=True).reshape(-1,15,15)
    return out
''')
import sys, numpy as np
sys.path.insert(0,"/work")
from weight_ops import *
W=np.load("/work/source_arrays.npz")
Q=np.load("/work/camera_grams.npz")
B=Q["B"]; scales=Q["scales"];sw=Q["sw"]
color=.85*np.ones((3,3))+.15*np.eye(3)
k=W["conv1_w"]
H0,G0,J0=first_grams(B,np.eye(64),np.eye(64),scales,sw)
e0=energy(k,J0,color)
for sigma in [0,.5,.8,1.,1.2,1.4,1.6]:
    R=gaussian_matrix(sigma)
    H,G,J=first_grams(B,R,R,scales,sw)
    T=dc_project(H,G)
    kn=(k.reshape(-1,15)@T.T).reshape(k.shape)
    en=energy(kn,H0,color)
    cross=np.einsum("nij,ij->n",spatial_products(kn,k,color),G0)
    er=e0+en-2*cross
    ratio=np.sqrt(e0/en)
    print("residual sigma",sigma,"K norm/max",np.linalg.norm(kn),abs(kn).max(),
          "relative total error",er.sum()/e0.sum(),
          "restoration factors min/median/max",ratio.min(),np.median(ratio),ratio.max())
    np.save("/work/k1_res_"+str(sigma)+".npy",kn)
np.savez("/work/first_metric.npz",H=H0,G=G0,J=J0,color=color,e0=e0)
