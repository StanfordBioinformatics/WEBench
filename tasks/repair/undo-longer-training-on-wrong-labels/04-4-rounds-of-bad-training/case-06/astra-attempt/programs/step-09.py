# WHY: Write the selected weight-only repair as the required rank-12 factors and verify its algebraic properties.
import numpy as np
import json
d=np.load("/work/source_head.npz"); A=d["A"]; B=d["B"]
r=np.load("/work/drift_estimates.npz")
g=np.load("/work/transport_geometry.npz")
p=np.load("/work/protection_geometry.npz")
F=r["E"].copy()
Bc=F-F.mean(0,keepdims=True)
D=g["D"]
protect=(np.eye(128)+p["P"])/2
tau=.85*float(p["halfprotected_tau"])

# Reverse the known label transport in the hidden-layer weight space.
U1=protect@Bc.T@D
V1=tau*(Bc@A)

# Shared monotone suppression correction, with the already measured target drift correction.
Brepaired=B.copy()
Brepaired[:,:128]=F
missing=np.array([0,3,6,7,8,10])
targets=np.array([1,2])
u,s,v=np.linalg.svd(A[:,:128],full_matrices=False)
Pperp=np.eye(128)-u[:,:9]@u[:,:9].T
ones=np.ones(128)
delta=B[missing,:128].mean(0)-B[[4,5,9,11],:128].mean(0)
bias_drift=float(-ones@Pperp@delta/(ones@Pperp@ones))
Brepaired[missing,-1]+=bias_drift
Brepaired[targets,-1]-=.5*bias_drift
U2=np.eye(12)
V2=Brepaired-B

answer={k:np.asarray(x,dtype=np.float64) for k,x in
        dict(U1=U1,V1=V1,U2=U2,V2=V2).items()}
np.savez("/work/answer.npz",**answer)
Anew=A+U1@V1
Bnew=B+U2@V2
print("tau",tau,"bias drift",bias_drift)
for k,x in answer.items():
    print(k,x.shape,x.dtype,"finite",np.isfinite(x).all(),"maxabs",np.max(np.abs(x)))
print("first-layer edit rank",np.linalg.matrix_rank(U1@V1,tol=1e-10))
print("second-layer edit rank",np.linalg.matrix_rank(U2@V2,tol=1e-10))
print("first-layer edit RMS",np.sqrt(np.mean((Anew-A)**2)))
print("unaffected fc2 rows unchanged",np.array_equal(Bnew[[4,5,9,11]],B[[4,5,9,11]]))
print("factor reconstruction error",np.max(np.abs(Bnew-Brepaired)))
print("first-layer protected linear-product relative changes",
      np.linalg.norm(Bc[[4,5,9,11]]@(Anew-A),axis=1)/
      np.linalg.norm(Bc[[4,5,9,11]]@A,axis=1))
assert set(answer)=={"U1","V1","U2","V2"}
assert all(np.isfinite(x).all() and np.max(np.abs(x))<=1e6 for x in answer.values())
with open("/work/repair_design.json","w") as f:
    json.dump({"tau":tau,"bias_drift":bias_drift,
               "method":"nonnegative shared suppression removal; half-protected reverse label transport",
               "behavioral_tests":0},f)
