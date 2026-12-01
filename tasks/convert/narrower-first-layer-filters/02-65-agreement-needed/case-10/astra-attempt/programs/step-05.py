# WHY: Construct analytic, DC-preserving projections and compare weight-metric errors and energies.
import numpy as np
W=np.load("/work/source_weights.npz")
ps=np.load("/work/metric_parameters.npz")
w=W["conv1_w"].reshape(32,3,15)
coords=np.load("/work/metric_geometry.npz")["coords"]
sel=np.flatnonzero(np.abs(coords[:,1])<=1)
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
N=256
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij"); f2=fx*fx+fy*fy
def cov(a,blur,f0):
    p=(f2+f0*f0)**(-a/2)*np.exp(-4*np.pi**2*blur**2*f2)
    c=np.fft.ifft2(p).real; c/=c[0,0]
    return c[dy%N,dx%N]
def mapper(k):
    ks=k[np.ix_(sel,sel)]
    p=np.linalg.solve(ks,k[sel,:]).T
    r=np.linalg.solve(ks,np.ones(9))
    r/=r.sum()
    p+=(1-p.sum(axis=1))[:,None]*r
    return p
def metric(v,kl,kc,r):
    l=v.sum(axis=1)/np.sqrt(3)
    c=v-l[:,None,:]/np.sqrt(3)
    return np.einsum("ni,ij,nj->n",l,kl,l)+r*np.einsum("nci,ij,ncj->n",c,kc,c)
def projected(w,p):
    al,ac,blur,lr,lf0=p
    kl=cov(al,blur,np.exp(lf0)); kc=cov(ac,blur,np.exp(lf0))
    pl=mapper(kl); pc=mapper(kc)
    l=w.sum(axis=1)/3
    c=w-l[:,None]
    v=(l@pl)[:,None]+c@pc
    return v,kl,kc,pl,pc
allv={}
for kind in ps.files:
    v,kl,kc,pl,pc=projected(w,ps[kind])
    r=np.exp(ps[kind][3])
    ve=np.zeros_like(w); ve[:,:,sel]=v
    es=metric(w,kl,kc,r); et=metric(ve,kl,kc,r)
    er=metric(w-ve,kl,kc,r)
    print("\nMODEL:",kind)
    print("mapping for missing left middle pixel (luma):")
    print(np.round(pl[5].reshape(3,3),4))
    print("mapping for missing left middle pixel (chroma):")
    print(np.round(pc[5].reshape(3,3),4))
    print("retained energy fractions:",np.round(et/es,3))
    print("relative errors:",np.round(er/es,3))
    print("DC constraint max error:",np.max(np.abs(v.sum(axis=2)-w.sum(axis=2))))
    allv[kind]=v.reshape(32,3,3,3)
    np.savez("/work/projection_"+kind+".npz",conv1_w=allv[kind],conv1_b=W["conv1_b"])
np.savez("/work/analytic_projections.npz",**allv)
