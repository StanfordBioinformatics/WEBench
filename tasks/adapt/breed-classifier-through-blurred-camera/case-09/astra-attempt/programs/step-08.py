# WHY: Estimate a two-parameter analytic metric from folded weight norms, then project camera-composed weights.
# This is optimization on weight norms only; no examples, activations, or network outputs are involved.
import sys,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from weight_ops import *
W=np.load("/work/source_arrays.npz");Q=np.load("/work/camera_grams.npz")
Js=np.load("/work/source_metric_scales.npz")["Js"]
scales=Q["scales"];sw0=Q["sw"];k=W["conv1_w"]
def objective(z):
    alpha,rho=z
    sw=sw0*scales**(alpha-2);sw/=sw.sum()
    J=np.einsum("s,sij->ij",sw,Js)
    C=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    e=energy(k,J,C)
    return np.var(np.log(e))
res=minimize(objective,[2.6,.93],method="L-BFGS-B",bounds=[(1.5,3.5),(.5,.99)],
             options={"ftol":1e-13,"gtol":1e-9})
alpha,rho=res.x
sw=sw0*scales**(alpha-2);sw/=sw.sum()
color=rho*np.ones((3,3))+(1-rho)*np.eye(3)
B=Q["B"]
H,G,J=first_grams(B,np.eye(64),np.eye(64),scales,sw)
T=dc_project(H,G)
kp=(k.reshape(-1,15)@T.T).reshape(k.shape)
e0=energy(k,J,color);en=energy(kp,H,color)
scale=np.sqrt(e0/en)
kn=kp*scale[:,None,None,None]
print("metric alpha, RGB correlation:",alpha,rho,"log-norm dispersion",np.sqrt(res.fun))
print("source per-filter metric squared norm:",np.round(e0,4))
print("inverse norm/max:",np.linalg.norm(kp),abs(kp).max())
print("normalization factors:",np.round(scale,4))
print("normalized inverse norm/max:",np.linalg.norm(kn),abs(kn).max())
for label,ks in [("source on camera",k),("projected",kp),("normalized",kn)]:
    ee=energy(ks,H,color)
    cross=np.einsum("nij,ij->n",spatial_products(ks,k,color),G)
    er=e0+ee-2*cross
    print(label,"relative first-operator error",er.sum()/e0.sum(),
          "correlation min/median/max",*(lambda a:(a.min(),np.median(a),a.max()))(cross/np.sqrt(ee*e0)))
    flat=ks.reshape(32,45);f0=k.reshape(32,45)
    C0=f0@np.kron(color,J)@f0.T
    Cn=flat@np.kron(color,H)@flat.T
    print("relative Gram discrepancy",np.linalg.norm(Cn-C0)/np.linalg.norm(C0))
np.savez("/work/final_metric.npz",H=H,G=G,J=J,alpha=alpha,rho=rho,color=color,scales=scales,sw=sw,e0=e0,k_projected=kp,k_normalized=kn,scale=scale)
