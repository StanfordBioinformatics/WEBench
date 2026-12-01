# WHY: Compare analytic inverse-filter allocations by weight-operator error,
# with no network evaluation or fitting to behavioral data.
import sys, numpy as np
sys.path.insert(0,"/work")
from kernel_design import *
z=np.load("/work/source_weights.npz")
b=z["cam_blur"]; B=blur_matrix(64,b)
w1=z["conv1_w"]; flat=w1.reshape(-1,15)
w2=z["conv2_w"].reshape(64,32,15)
R0,T0,Q0=first_matrices(B,np.eye(64))
base=np.einsum("ni,ij,nj->",flat,Q0,flat)
saved={}
for fraction in (0.,.125,.25,.5,.75,1.):
    G=blur_matrix(64,residual_taps(b,fraction))
    R,T,Q=first_matrices(B,G)
    F=sum_preserving_solve(R,T)
    wn=(flat@F.T).reshape(w1.shape)
    ff=wn.reshape(-1,15)
    err1=(np.einsum("ni,ij,nj->",ff,R0,ff)
          -2*np.einsum("ni,ij,nj->",ff,T0,flat)+base)
    RR,TT,QQ=path_grams(B,wn,w1)
    energy=kernel_energy(w2,QQ)
    err2base=(kernel_energy(w2,RR)-2*kernel_energy(w2,TT)+energy)
    print("\nresidual fraction",fraction,"first weight ratio",
          round(np.linalg.norm(wn)/np.linalg.norm(w1),3),
          "first error",round(np.sqrt(max(0,err1)/base),4),
          "uncorrected path error",round(np.sqrt(max(0,err2base)/energy),4))
    saved[f"first_{fraction}"]=wn
    for ridge in (0.,.1,1.):
        Fs=np.stack([sum_preserving_solve(r+ridge*q,t+ridge*q)
                     for r,t,q in zip(RR,TT,QQ)])
        v=np.einsum("iab,oib->oia",Fs,w2)
        err=kernel_energy(v,RR)-2*np.einsum("oiu,iuv,oiv->",v,TT,w2)+energy
        change=kernel_energy(v-w2,QQ)/energy
        print(" ridge",ridge,"path error",round(np.sqrt(max(0,err)/energy),4),
              "second norm ratio",round(np.linalg.norm(v)/np.linalg.norm(w2),3),
              "relative source-metric change",round(np.sqrt(max(0,change)),3),
              "largest second weight",round(np.max(np.abs(v)),3))
        saved[f"second_{fraction}_{ridge}"]=v.reshape(z["conv2_w"].shape)
np.savez("/work/two_layer_operator_designs.npz",**saved)
