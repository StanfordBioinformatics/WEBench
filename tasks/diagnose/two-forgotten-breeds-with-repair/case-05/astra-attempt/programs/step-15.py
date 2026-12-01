# WHY: Resolve the intercept ambiguity in the weight-based drift estimate and report resulting analytic correction scales.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/original.npz"); q=np.load("/work/padding_contractions.npz")
a=np.load("/work/analytic_repairs.npz")
b=z["conv5_b"]; t=q["S5"].sum(axis=1)
saved={}
for label in ["linear","positive_conv5","fully_gated","leaky_0.1","leaky_0.25","leaky_0.5"]:
    G=a[label+"_gradient"]
    Gc=G-G.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(Gc,axis=1)
    A=np.column_stack([np.ones(128),-t,-G[0]/norms[0],-G[1]/norms[1]])
    sol=lsq_linear(A,b,bounds=([-np.inf,.25,0,0],[np.inf,1.2,np.inf,np.inf]))
    drift=-sol.x[2:]@(G[[0,1]]/norms[[0,1],None])
    corr=-G@drift
    selfcorr=sol.x[2:]*np.sum(G[[0,1]]**2,axis=1)/norms[[0,1]]
    print(label,"healthy intercept estimate",round(float(sol.x[0]),4),
          "mean",round(float(sol.x[1]),4),
          "bias corrections",np.round(corr[:2],4),
          "own-direction contributions",np.round(selfcorr,4),
          "direction means",np.round(G.mean(axis=1)[:2],4))
    saved[label+"_uncentered_correction"]=corr
    saved[label+"_uncentered_drift"]=drift
    saved[label+"_fit"]=sol.x
np.savez("/work/uncentered_repairs.npz",**saved)
