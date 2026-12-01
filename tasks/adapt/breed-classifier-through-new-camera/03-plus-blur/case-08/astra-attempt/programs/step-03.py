# WHY: Infer a rough colour centre from folded parameter relations, and construct
# coefficient-space Gram matrices for blur inversion. No network is evaluated.
import numpy as np
from scipy.linalg import lstsq
w=np.asarray(W["conv1_w"])
dc=w.sum((2,3))
bias=np.asarray(W["conv1_b"])
for intercept in (False,True):
    design=np.column_stack((-dc,np.ones(32))) if intercept else -dc
    coef=lstsq(design,bias)[0]
    print("folded-bias parameter relation; common beta",intercept,
          "coefficients",coef,"residual RMS",np.sqrt(np.mean((design@coef-bias)**2)))
# Cosine eigenbasis of the exact 64-pixel, no-edge-repeat reflected blur.
N=64
freq=np.pi*np.arange(N)/(N-1)
V=np.cos(np.outer(np.arange(N),freq))
V/=np.sqrt(np.sum(V*V,axis=0,keepdims=True))
blur=np.asarray(W["cam_blur"])
lam=np.cos(np.outer(freq,np.arange(-5,6)))@blur
# Each table contains inner products of shifted sampling operators, not activations.
def shift_grams(offsets):
    ids=2*np.arange(32)
    shifts=[]
    for d in offsets:
        ii=ids+d
        shifts.append(V[np.clip(ii,0,N-1)]*((ii>=0)&(ii<N))[:,None])
    shifts=np.stack(shifts)
    return np.einsum("apk,bpk->abk",shifts,shifts)
Y=shift_grams(np.arange(-1,2))
X=shift_grams(np.arange(-2,3))
def gram(s):
    return np.einsum("abk,kl,cdl->acbd",Y,s,X,optimize=True).reshape(15,15)
k=np.arange(N)
base=1+k[:,None]**2+k[None,:]**2
crgb=.8*np.ones((3,3))+.2*np.eye(3)
for alpha in (1.5,2.0,2.5,3.0):
    S=base**(-alpha/2)
    S*=N*N/S.sum()  # unit average spatial variance
    G=gram(S)/1024
    R=gram(S*lam[:,None]*lam[None,:])/1024
    Q=gram(S*lam[:,None]**2*lam[None,:]**2)/1024
    T=np.linalg.solve(Q,R)
    wf=w.reshape(32,3,15)
    v0=np.einsum("oci,ij,odj,cd->o",wf,G,wf,crgb)
    wd=wf@T.T
    v1=np.einsum("oci,ij,odj,cd->o",wd,Q,wd,crgb)
    print("spectral exponent",alpha,"source kernel metric norm range/median",
          np.round(np.sqrt(np.quantile(v0,[0,.25,.5,.75,1])),4),
          "retained squared norm median",np.median(v1/v0),
          "deblur coefficient norm factor",np.linalg.norm(wd)/np.linalg.norm(wf),
          "blurred prior variance",(S*lam[:,None]**2*lam[None,:]**2).sum()/(N*N))
    np.savez("/work/operator_alpha_%s.npz"%str(alpha),
             G=G,R=R,Q=Q,T=T,S=S,lam=lam,crgb=crgb)
