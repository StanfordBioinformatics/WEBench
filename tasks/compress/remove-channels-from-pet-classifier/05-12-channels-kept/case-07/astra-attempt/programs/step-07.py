# WHY: Measure diagonal quadratic weight-tensor projections in the retained rank-12 basis.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
D=np.load("/work/source_weights.npz")
Z=np.load("/work/linear_analysis.npz")
P=np.load("/work/pooled_analysis.npz")
# Blend two weight-derived upstream metrics, retaining an isotropic component.
S0=P["pooled"]@P["pooled"].T
S1=np.load("/work/metric_full.npz")["S"]
S2=np.load("/work/metric_summed.npz")["S"]
S=.25*S0/np.trace(S0)+.375*S1/np.trace(S1)+.375*S2/np.trace(S2)
ev,U=np.linalg.eigh(S); U=U[:,::-1][:,:12]
F=Z["F"]; A=D["fc1_w"]
K=U.T@Z["M"]
B2=A*(.5*Z["phi"]/D["bn6_gamma"])
cross=F@K.T
num=np.einsum("ok,oi,ik->k",U,B2,cross**2)
den=np.sum(K*K,axis=1)**2
lam=num/den
sig=np.linalg.norm(K,axis=1)
target=2*sig*np.abs(lam)
def mills(r):
    return np.exp(-.5*r*r)/np.sqrt(2*np.pi)/ndtr(r)
rs=np.array([brentq(lambda r:mills(r)-t,-20,15) if t>1e-15 else 15 for t in target])
captured=np.sum(num*num/den)
print("blended weight energy retained",float(np.trace(U.T@S@U)/np.trace(S)))
print("linear factors norms",np.round(sig,5))
print("quadratic projection coefficients",np.round(lam,6))
print("implied positive ReLU offsets",np.round(rs,5))
print("quadratic norm fraction captured",float(captured/np.trace(P["Q"])))
print("unweighted pooled energy retained",
      float(np.trace(U.T@S0@U)/np.trace(S0)))
np.savez("/work/refinement_analysis.npz",U=U,K=K,lam=lam,sig=sig,r=rs,S=S)
