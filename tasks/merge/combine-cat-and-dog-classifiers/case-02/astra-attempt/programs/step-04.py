# WHY: Build algebraic filter-Gram descriptors to assess weight-only compression.
import numpy as np
from scipy.linalg import eigh
z=np.load("/work/sources.npz")
def psqrt(g):
    d,v=eigh((g+g.T)/2)
    return (v*np.sqrt(np.maximum(d,0)))@v.T
def spatial(n,ell):
    d=np.arange(n)[:,None]-np.arange(n)[None,:]
    return .9*np.exp(-.5*(d/ell)**2)+.1*np.eye(n)
def desc(w,b,g,ell=1.0):
    if w.ndim==2: w=w[:,:,None,None]
    a=np.einsum('oihw,ij->ojhw',w,psqrt(g),optimize=True)
    a=np.einsum('oihw,hk,wl->oikl',a,psqrt(spatial(w.shape[2],ell)),psqrt(spatial(w.shape[3],ell)),optimize=True)
    return np.concatenate([a.reshape(len(w),-1),b[:,None]],1)
def geom(d):
    n=np.linalg.norm(d,axis=1)
    c=(d@d.T)/np.maximum(n[:,None]*n[None,:],1e-12)
    return np.outer(n,n)*((1+np.clip(c,-1,1))/2)**2
def report(name,g):
    n=np.sqrt(np.maximum(np.diag(g),1e-15)); c=g/np.outer(n,n)
    np.fill_diagonal(c,-1)
    ev=eigh(g,eigvals_only=True)[::-1]
    print(name,"nearest descriptor cos",np.round(np.quantile(c.max(1),[0,.25,.5,.75,1]),3),
          "rank90",np.searchsorted(np.cumsum(ev),.9*sum(ev))+1,
          "scale",np.round(np.quantile(n,[0,.25,.5,.75,1]),3))
for s in "AB":
    d1=desc(z[s+"_c1_W"],z[s+"_c1_b"],.8*np.ones((3,3))+.2*np.eye(3),2.)
    g1=geom(d1); report(s+" c1",g1)
    d2=desc(z[s+"_c2_W"],z[s+"_c2_b"],g1,.75)
    g2=geom(d2); report(s+" c2",g2)
    d3=desc(z[s+"_c3_W"],z[s+"_c3_b"],g2,.75)
    g3=geom(d3)
    w4=z[s+"_c4_W"][:,0,:,0]
    q4=(w4@spatial(7,.8)@w4.T)*g3+np.outer(z[s+"_c4_b"],z[s+"_c4_b"])
    n=np.sqrt(np.maximum(np.diag(q4),1e-15))
    g4=np.outer(n,n)*((1+np.clip(q4/np.outer(n,n),-1,1))/2)**2
    report(s+" h",g4)
    d5=desc(z[s+"_c5_W"],z[s+"_c5_b"],g4,.7)
    g5=geom(d5)
    gr=g4+g5
    report(s+" joint h,c5",gr)
    df=desc(z[s+"_fc_W"],z[s+"_fc_b"],gr,1)
    gf=geom(df); report(s+" fc",gf)
np.savez("/work/descriptor_settings.npz",color=.8,ell1=2.,ell2=.75,ell3=.75,ell4=.8,ell5=.7)
