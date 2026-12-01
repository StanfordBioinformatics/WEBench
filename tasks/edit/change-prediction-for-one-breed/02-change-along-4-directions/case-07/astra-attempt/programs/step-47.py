# WHY: Write a fixed analytic prototype-direction transplant using only summary statistics and weights, without fitting or behavioral search.
import numpy as np, json, hashlib
s=np.load("/work/summaries.npz")
w=np.load("/work/weights.npz")
A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]; c=w["fc2_b"]
p=128

# Global covariance metric: fixed 50% isotropic shrinkage, with augmentation variance included.
C0=s["C"]+s["Cv"]
Cmetric=0.5*C0+0.5*np.trace(C0)/p*np.eye(p)
d=s["mu_t"]-s["mu_b"]
q0=np.linalg.solve(Cmetric,d)
distance2=float(d@q0)
q=q0/distance2
sigma=float(np.sqrt(q@Cmetric@q))
threshold=max(0.5,2.0*sigma)

# In proportion space the target mean has coordinate 1 and the background mean 0.
# Multiplying the affine gate by sum(g) makes it a homogeneous linear row in g.
gate=q-(float(q@s["mu_b"])+threshold)*np.ones(p)

# Select a receiver solely by a baseline perturbation bound and output-gap conditioning.
gap=B[3]-B[:3].max(axis=0)
span=np.ptp(B,axis=0)
baseline_bound=span*np.linalg.norm(np.c_[A,b],axis=1)
eligible=np.flatnonzero(gap>1e-6)
cost=baseline_bound[eligible]*span[eligible]/gap[eligible]
k=int(eligible[np.argmin(cost)])

# Weight-only upper bounds on competing margins after removing the receiver.
# Gain gives a conservative dominance scale for a gate excess of 0.1.
ratios=[]
for j in range(3):
    pos=np.maximum(B[j]-B[3],0)
    pos[k]=0
    linear_bound=float(np.max(pos@np.maximum(A,0)))
    constant_bound=max(float(pos@np.maximum(b,0)+c[j]-c[3]),0.0)
    ratios.append((linear_bound+constant_bound/float(s["mass_mean"]))/(B[3,k]-B[j,k]))
gain=10.0*max(ratios)

delta=np.r_[gain*gate-A[k],-b[k]]
scale=np.sqrt(max(1.0,float(np.max(np.abs(delta)))))
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
U[k,0]=scale
V[0]=delta/scale
assert np.all(np.isfinite(U)) and np.all(np.isfinite(V))
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
info=dict(receiver=k,metric_distance_squared=distance2,sigma=sigma,
          threshold=threshold,gain=gain,rank=1,baseline_bound=float(baseline_bound[k]))
json.dump(info,open("/work/design.json","w"),indent=2)
print(info)
print("Factor maxima",np.abs(U).max(),np.abs(V).max())
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
