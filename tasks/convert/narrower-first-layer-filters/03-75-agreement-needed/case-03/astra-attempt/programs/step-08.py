# WHY: Build a colour-separated weight alignment and compare weight-space and composed-kernel errors.
import numpy as np
from scipy.linalg import null_space
z=np.load("/work/source_weights.npz"); Q=np.load("/work/colour_basis.npy")
geo=np.load("/work/compression_geometry.npz")
a=geo["a"]; K=geo["K"]; ix=geo["inside"]; vn=geo["vn"]; m=geo["m"]
vg=np.load("/work/gram_colour_weights.npy")
vp=np.empty_like(vn)
for c in range(3):
    Ks=K[c]; Ki=Ks[np.ix_(ix,ix)]; Kis=Ks[ix,:]
    ev,U=np.linalg.eigh(Ki)
    invK=(U/np.sqrt(ev))@U.T
    B=invK@np.ones((9,1)); P=null_space(B.T)
    Tmin=a[:,c].sum(axis=1)[:,None]@np.linalg.solve(B.T@B,B.T)
    Gs=a[:,c]@Ks@a[:,c].T
    er,Ur=np.linalg.eigh(Gs-Tmin@Tmin.T)
    order=np.argsort(er)[::-1]; er=er[order]; Ur=Ur[:,order]
    F=Ur[:,:8]*np.sqrt(np.maximum(er[:8],0))
    M=a[:,c]@Kis.T@invK
    u,s,vt=np.linalg.svd(F.T@M@P,full_matrices=False)
    vp[:,c]=(Tmin+F@(u@vt)@P.T)@invK
kii=K[:,ix][:,:,ix]
es=np.einsum("oci,cij,ocj->o",a,K,a)
em=np.einsum("oci,cij,ocj->o",m,kii,m)
def renorm(v):
    r=v-m
    er=np.einsum("oci,cij,ocj->o",r,kii,r)
    return m+np.sqrt(np.maximum(es-em,0)/np.maximum(er,1e-15))[:,None,None]*r
vp=renorm(vp)
vb=renorm(.5*vn+.5*vp)
for name,vc in [("colour_gram",vp),("blend",vb)]:
    ww=np.einsum("kc,okuv->ocuv",Q,vc.reshape(32,3,3,3))
    np.savez("/work/"+name+".npz",conv1_w=ww.astype(np.float64),conv1_b=z["conv1_b"])
np.save("/work/colour_gram_weights.npy",vp)
np.save("/work/blend_colour_weights.npy",vb)
gs=np.einsum("oci,cij,pcj->op",a,K,a)
for name,vc in [("norm",vn),("joint",vg),("colour",vp),("blend",vb)]:
    gn=np.einsum("oci,cij,pcj->op",vc,kii,vc)
    xc=np.einsum("oci,cij,ocj->o",vc,K[:,ix,:],a)
    ec=np.diag(gn)
    cols=np.einsum("oci,cij,ocj->oc",vc,kii,vc).sum(axis=0)
    print(name,"Gram error",round(np.linalg.norm(gn-gs)/np.linalg.norm(gs),4),
          "coefficient loss",round(np.sum(es+ec-2*xc),4),
          "colour energy totals",np.round(cols,4),
          "max weight",round(np.max(np.abs(vc)),4))
print("Source colour energy totals:",np.round(np.einsum("oci,cij,ocj->oc",a,K,a).sum(axis=0),4))
# Exact composition of coefficient tensors only; no pixels or activation functions.
def compose(w):
    q=np.zeros((64,3,11,9),dtype=np.float64)
    for y in range(5):
        for x in range(3):
            q[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icuv->ocuv",z["conv2_w"][:,:,y,x],w)
    return np.einsum("kc,ocuv->okuv",Q,q).reshape(64,3,99)
S=compose(z["conv1_w"])
ps=np.array([(y,x) for y in range(-5,6) for x in range(-4,5)])
d=ps[:,None,:]-ps[None,:,:]
N=512; f=2*np.pi*np.fft.fftfreq(N); r2=f[:,None]**2+f[None,:]**2
alpha,sigma=geo["metric"][:2]; kappa=np.exp(geo["metric"][2])
KL=[]
for c in range(3):
    sp=(kappa*kappa+r2)**(-(alpha+(.4 if c else 0))/2)*np.exp(-sigma*sigma*r2)
    cv=np.fft.ifft2(sp).real; cv/=cv[0,0]
    KL.append(cv[d[:,:,0]%N,d[:,:,1]%N]*geo["colour_strength"][c])
KL=np.array(KL)
se=np.einsum("oci,cij,ocj->o",S,KL,S)
for name in ["projected","norm_preserved","gram_preserved","colour_gram","blend"]:
    cc=np.load("/work/"+name+".npz")
    wp=np.pad(cc["conv1_w"],((0,0),(0,0),(0,0),(1,1)))
    T=compose(wp)
    te=np.einsum("oci,cij,ocj->o",T,KL,T)
    ce=np.einsum("oci,cij,ocj->o",T,KL,S)
    print(name,"composed weighted error",round(np.sum(se+te-2*ce)/se.sum(),4),
          "composed norm ratio mean/sd",round(np.mean(np.sqrt(te/se)),4),
          round(np.std(np.sqrt(te/se)),4))
