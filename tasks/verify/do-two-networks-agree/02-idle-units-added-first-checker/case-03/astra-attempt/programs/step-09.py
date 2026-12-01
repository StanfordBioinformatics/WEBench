# WHY: Obtain exact full-box LP maxima for concave second-layer pre-activations using ReLU epigraphs.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

s=np.load("/work/algebra_state.npz")
r1=s["refs1"][:,:17]
m=len(r1)
# g_k >= r1[k,0] + r1[k,1:] x, and g_k >= 0.
Aub=np.hstack([r1[:,1:],-np.eye(m)])
bub=-r1[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in s["hi1"][17:17+m]]
refs=s["refs2"]
upper=np.full(len(refs),np.inf)
points=np.full((len(refs),16),np.nan)
lp_values=np.full((len(refs),16+m),np.nan)
eligible=[]
for k,e in enumerate(refs):
    if np.all(e[17:17+m]<=0):
        eligible.append(k)
        obj=-np.r_[e[1:17],e[17:17+m]]
        res=linprog(obj,A_ub=csr_matrix(Aub),b_ub=bub,bounds=bounds,method="highs")
        assert res.success,res.message
        upper[k]=e[0]-res.fun
        points[k]=res.x[:16]
        lp_values[k]=res.x
print("Concave groups:",len(eligible))
print("Maximum-preactivation quantiles:",np.quantile(upper[eligible],[0,.1,.25,.5,.75,.9,1]))
live=[k for k in eligible if upper[k]>1e-8]
dead=[k for k in eligible if upper[k]<=0]
print("Provably inactive groups:",len(dead))
print("Positive-maximum groups:",[(int(k),float(upper[k])) for k in live])
np.savez("/work/concave_bounds.npz",upper=upper,points=points,lp_values=lp_values,eligible=np.array(eligible))
