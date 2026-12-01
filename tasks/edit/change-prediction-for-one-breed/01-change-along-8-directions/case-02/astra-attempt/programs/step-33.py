# WHY: Apply an explicit nuisance-direction projection, without fitting outputs or tuning constants.
import numpy as np
import shutil
shutil.copyfile("/work/answer.npz","/work/initial_edit.npz")
d=np.load("/work/design_record.npz")
s=np.load("/work/aug_summaries.npz")
mt=d["target_mean"]; mb=d["background_mean"]
v=d["direction"]
u=s["means"][13]-mb
u=u/np.linalg.norm(u)
vp=v-u*(u@v)
vp=vp/(vp@(mt-mb))
onset=float(d["onset"])
gate=np.r_[vp,-vp@(mb+onset*(mt-mb))]/(1-onset)
B=np.column_stack([W["fc1_w"],W["fc1_b"]])
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for j,(neuron,coeff) in enumerate(zip(d["neurons"].astype(int),d["coefficients"])):
    U[neuron,j]=1
    V[j]=coeff*float(d["gain"])*gate-B[neuron]
assert np.isfinite(V).all() and np.max(np.abs(V))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/projection_record.npz",nuisance_direction=u,direction=vp,gate=gate)
print("Residual direction orthogonality:",vp@u)
print("Gate direction norm before, after:",
      np.linalg.norm(d["gate"][:-1]),np.linalg.norm(gate[:-1]))
print("Rank:",np.linalg.matrix_rank(U@V),"max entry:",np.max(np.abs(V)))
