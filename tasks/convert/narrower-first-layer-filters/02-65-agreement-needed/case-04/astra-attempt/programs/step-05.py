# WHY: Examine how a fixed antialiasing term changes kernel-space geometry.
# This constructs analytic metrics and transforms weights only; no images or network runs.
import sys, numpy as np
sys.path.insert(0,"/work")
from kernel_design import *
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
imp=np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3))

def smooth_metric(alpha=2.3,blur=0.0):
    scales=0.25*2.**(np.arange(17)/2)
    masses=scales**(alpha-2)
    widths2=scales**2+2*blur**2
    masses=masses*scales**2/widths2
    K=sum(a*np.exp(-D2/(2*s2)) for s2,a in zip(widths2,masses))
    return K/K[0,0]

for alpha,blur in [(2.3,0),(2.3,.3),(2.3,.4),(2.3,.5),(2.4,.4),(2.2,.4)]:
    K=smooth_metric(alpha,blur); P,z=project(K); A=K[np.ix_(KEEP,KEEP)]
    q=w@P.T
    dc=w.sum(2)[:,:,None]*z
    r=q-dc
    es=color_energy(w,K); ed=color_energy(dc,A); er=color_energy(r,A)
    gain=np.sqrt(np.maximum(es-ed,0)/np.maximum(er,1e-15))
    out=dc+gain[:,None,None]*r
    emb=np.zeros_like(w); emb[:,:,KEEP]=out
    err=color_energy(w-emb,K)
    print(f"\nalpha {alpha}, blur {blur}, nearest metric {K[7,8]:.4f}")
    print("source norm spread",round(np.std(np.log(es))/2,4),
          "weighted kernel loss",round((err*imp).sum()/(es*imp).sum(),4))
    print("source norms",np.round(np.sqrt(es),2))
    print("gain range",np.round([gain.min(),np.median(gain),gain.max()],3))
    print("omitted middle-left redistribution:\n",np.round(P[:,5].reshape(3,3),3))
    print("filter 28 RGB column sums",np.round(out[28].sum(0).reshape(3,3).sum(0),3))
