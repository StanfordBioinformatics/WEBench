# WHY: Estimate a bounded, physically signed first-layer drift from weights alone and inspect the proposed parameter change.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
A,b,B,c=(D[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))
groups=[([0,5,8],3),([4,9,11],10)]
Bc=B.copy()
eta=[]
for src,t in groups:
    e=float((B[t].mean()-B[src].mean())/2)
    eta.append(e)
    Bc[src]+=e
    Bc[t]-=e
sources=np.concatenate([Bc[src] for src,t in groups],axis=0)
differences=np.concatenate([Bc[t][None,:]-Bc[src] for src,t in groups],axis=0)
E=((Bc-Bc.mean(0))**2).sum(0)
N=((A-A.mean(1,keepdims=True))**2).sum(1)
X=np.column_stack([np.ones(128),E-E.mean(),N-N.mean()])
m=A.mean(1)
cap=1.25*np.mean(eta)
def drift(p):
    # This is a scalar weight-statistic model, not a network forward pass.
    gate_coeff=np.maximum(p[3]+p[4]*sources,0.0)
    raw=(differences*gate_coeff).sum(0)
    return cap*np.tanh(raw/cap)
def residual(p):
    return X@p[:3]+drift(p)-m
p0=np.array([.005,.25,.01,.046,.288])
fit=least_squares(residual,p0,
                  bounds=([-np.inf,-np.inf,-np.inf,0,0],
                          [np.inf,np.inf,np.inf,np.inf,np.inf]),
                  max_nfev=1000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
delta=drift(fit.x)
print("Output shifts:",eta)
print("First-layer cap:",cap)
print("Weight-statistic coefficients:",fit.x)
print("Weight-statistic residual RMS:",np.sqrt(np.mean(residual(fit.x)**2)))
print("Drift mean/std/range:",delta.mean(),delta.std(),delta.min(),delta.max())
print("Gate coefficient clipped fraction:",np.mean(fit.x[3]+fit.x[4]*sources<0))
print("First-layer row means before/after:",
      np.quantile(m,[0,.1,.5,.9,1]),np.quantile(m-delta,[0,.1,.5,.9,1]))
Anew=A-delta[:,None]
print("fc1 Frobenius norms before/after/difference:",
      np.linalg.norm(A),np.linalg.norm(Anew),np.linalg.norm(Anew-A))
print("fc1 top singular values after:",np.linalg.svd(Anew,compute_uv=False)[:12])
print("fc2 Frobenius norms before/after/difference:",
      np.linalg.norm(B),np.linalg.norm(Bc),np.linalg.norm(Bc-B))
np.savez("/work/repair_design.npz", delta=delta, eta=np.array(eta),
         coefficients=fit.x, cap=np.array(cap))
