# WHY: Construct the stated moment-based gated edit; solve only fixed output-weight geometry.
import numpy as np
from scipy.optimize import minimize

M=np.load("/work/concept_moments.npz")
u=M["direction"]; mt=M["mt"]; mn=M["mn"]; mk=M["mk"]
sn=np.sqrt(u@M["Cn"]@u)
sk=np.sqrt(u@M["Ck"]@u)
# Predetermined safety guards, not an optimized decision threshold.
theta=max(float(u@mn+2*sn),float(u@mk+2*sk))
centroid_excess=float(u@mt-theta)
assert centroid_excess>0
gain=16.0/centroid_excess

A=np.load("/work/fc1_w.npy"); b=np.load("/work/fc1_b.npy")
C=np.load("/work/fc2_w.npy")
ids=M["donor_ids"].astype(int)
# Adding this nonnegative hidden direction changes logits by
# (-1,+1,0,0), up to an irrelevant common offset.
D=np.vstack([C[1,ids]-C[j,ids] for j in (0,2,3)])
desired=np.array([2.,1.,1.])
x0=np.linalg.lstsq(D,desired,rcond=None)[0]  # Weight-only geometry, no example targets.
res=minimize(lambda a: 0.5*(a@a),np.maximum(x0,0),
             jac=lambda a:a,method="SLSQP",bounds=[(0,None)]*4,
             constraints={"type":"eq","fun":lambda a:D@a-desired,
                          "jac":lambda a:D},
             options={"ftol":1e-12,"maxiter":1000})
assert res.success, res.message
alpha=res.x
assert np.max(np.abs(D@alpha-desired))<1e-8
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
for k,j in enumerate(ids):
    U[j,k]=1.
    V[k,:128]=alpha[k]*gain*u-A[j]
    V[k,128]=-alpha[k]*gain*theta-b[j]
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/edit_design.npz",direction=u,theta=theta,gain=gain,
         donor_ids=ids,alpha=alpha,output_direction=C[:,ids]@alpha)
print("Donors:",ids)
print("Weight-only nonnegative mixing:",alpha)
print("Induced logit direction:",C[:,ids]@alpha)
print("Guard:",theta,"centroid excess:",centroid_excess,"gain:",gain)
print("Rank:",np.linalg.matrix_rank(U@V))
print("Largest submitted entry:",max(np.abs(U).max(),np.abs(V).max()))
