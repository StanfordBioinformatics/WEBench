# WHY: Derive analytic bias corrections from the inferred conv5 drift using weight contractions only.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
z=np.load("/work/original.npz"); q=np.load("/work/padding_contractions.npz")
H=z["fc2_w"]-z["fc2_w"].mean(axis=0); F=z["fc1_w"]; V=q["V6"]
b=z["conv5_b"]; t=q["S5"].sum(axis=1)
pair=(0,1)
grads={}
grads["linear"]=H@F@V
grads["positive_conv5"]=np.maximum(grads["linear"],0)
grads["fully_gated"]=np.maximum(np.maximum(np.maximum(H,0)@F,0)@V,0)
for leak in [.1,.25,.5]:
    def lr(a):
        return np.maximum(a,0)+leak*np.minimum(a,0)
    grads[f"leaky_{leak}"]=lr(lr(lr(H)@F)@V)
stats={}
for label,G in grads.items():
    Gc=G-G.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(Gc,axis=1)
    Gn=Gc/norms[:,None]
    A=np.column_stack([np.ones(128),-t,-Gn[0],-Gn[1]])
    sol=lsq_linear(A,b,bounds=([-np.inf,.25,0,0],[np.inf,1.2,np.inf,np.inf]))
    drift=-sol.x[2:]@Gn[[0,1]]
    corr=-G@drift
    print(label,"norms",np.round(norms[:2],4),
          "fit",np.round(sol.x,4),"resid",round(float(np.linalg.norm(A@sol.x-b)),4),
          "corrections",np.round(corr,4))
    stats[label+"_drift"]=drift
    stats[label+"_correction"]=corr
    stats[label+"_gradient"]=G
# Linear all-active path needs a gate factor; the other paths already use sign-dependent attenuation.
np.savez("/work/analytic_repairs.npz",**stats)
