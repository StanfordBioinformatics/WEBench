# WHY: Construct the rank-at-most-12 repair from the weight-only drift estimates, with modest shrinkage for uncertainty.
import numpy as np
import json
D=np.load("/work/head_original.npz")
A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); R=G["R"]
E=np.load("/work/output_shift_estimate.npz")

# Output drift: empirical-Bayes estimate in the residual weight subspace.
d=float(E["d"])
v=np.maximum(d+float(E["shrink"])*E["shape"],0.0)
v*=d/v.mean()
loading=E["loading"]
output_reversal=0.95
estimated_delta_Q=output_reversal*loading[:,None]*v[None,:]
Q_repaired=Q-estimated_delta_Q

# First-layer drift: collapse directions at the inferred trajectory midpoint.
Q_mid=Q-0.5*estimated_delta_Q
Z=(R@Q_mid).T
m=F.mean(axis=1)
Fc=F-m[:,None]
Qc=Q_repaired-Q_repaired.mean(axis=0,keepdims=True)
S=np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.sum(Qc**2,axis=0)]
X=np.c_[S,Z]
coef=np.linalg.lstsq(X,m,rcond=None)[0]
first_reversal=0.90
drift=first_reversal*(Z@coef[-2:])

# Rank-one augmented first-layer edit, padded to the required factor shapes.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.0
V1[0,128]=1.15

# Output bias gradients are less intermittently masked than weight gradients.
delta_B=np.zeros((12,129),dtype=np.float64)
delta_B[:,:128]=-estimated_delta_Q
delta_B[:,128]=-output_reversal*loading*(1.25*d)
U2=np.eye(12,dtype=np.float64)
V2=delta_B

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
np.savez("/work/answer.npz",**answer)

unaffected=[0,3,6,7]
assert np.array_equal(delta_B[unaffected],np.zeros((4,129)))
print("saved /work/answer.npz")
print("factor shapes:", {k:x.shape for k,x in answer.items()})
print("edit ranks:", np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("edit norms:",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("collapse coefficients:",coef[-2:])
print("first-layer correction mean/std:",drift.mean(),drift.std())
print("output donor/recipient mean reversals:",
      output_reversal*d,output_reversal*float(E["t"]))
print("unaffected output rows unchanged:",np.all(delta_B[unaffected]==0))
print("largest submitted magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
with open("/work/repair_notes.json","w") as f:
    json.dump({
        "method":"weight-only spectral residual and midpoint collapse-drift reversal",
        "first_layer_reversal":first_reversal,
        "output_reversal":output_reversal,
        "collapse_coefficients":coef[-2:].tolist(),
        "network_executions":0,
        "photograph_tests":0
    },f,indent=2)
