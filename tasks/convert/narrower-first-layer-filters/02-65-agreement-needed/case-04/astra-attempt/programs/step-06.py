# WHY: Compare the same weight projection with and without exact zero-padding masks.
import sys, numpy as np
sys.path.insert(0,"/work")
from kernel_design import *

w=np.asarray(W["conv1_w"]).reshape(32,3,15)
scales=.25*2.**(np.arange(17)/2)
alpha,blur,rho=2.2,.4,.93
widths2=scales**2+2*blur**2
masses=scales**(alpha-2)*scales**2/widths2
K=sum(a*np.exp(-D2/(2*s2)) for a,s2 in zip(masses,widths2))
K/=K[0,0]
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
coords=centres[:,None,:]+POS[None,:,:]
masks=np.all((coords>=0)&(coords<64),axis=2).astype(float)
pad_fraction=masks.T@masks/len(masks)
Kpad=K*pad_fraction

def make(Kuse):
    P,z=project(Kuse)
    A=Kuse[np.ix_(KEEP,KEEP)]
    q=w@P.T
    dc=w.sum(2)[:,:,None]*z
    r=q-dc
    es=color_energy(w,Kuse,rho)
    ed=color_energy(dc,A,rho)
    er=color_energy(r,A,rho)
    gain=np.sqrt(np.maximum(es-ed,0)/np.maximum(er,1e-15))
    out=dc+gain[:,None,None]*r
    return out,gain,z

q0,g0,z0=make(K)
qp,gp,zp=make(Kpad)
for name,q,g,z in [("interior-only",q0,g0,z0),("padding-aware",qp,gp,zp)]:
    emb=np.zeros_like(w); emb[:,:,KEEP]=q
    print("\n",name)
    print("contrast gains:",np.round(g,3))
    print("DC basis:\n",np.round(z.reshape(3,3),3))
    for metname,met in [("interior",K),("with padding",Kpad)]:
        es=color_energy(w,met,rho)
        err=color_energy(w-emb,met,rho)
        print(metname,"relative weight-metric loss:",round(err.sum()/es.sum(),5))
    print("filter 28 RGB sum:\n",np.round(q[28].sum(0).reshape(3,3),3))
print("\nRelative coefficient difference:",np.linalg.norm(qp-q0)/np.linalg.norm(q0))
np.savez("/work/design_metrics.npz",K=K,Kpad=Kpad,keep=KEEP,rho=np.array(rho))
