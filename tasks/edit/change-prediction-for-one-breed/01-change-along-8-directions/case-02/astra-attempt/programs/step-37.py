# WHY: Synthesize a margin-transfer gate using weight products and the existing concept direction.
import numpy as np
import shutil
shutil.copyfile("/work/answer.npz","/work/projected_edit.npz")
d=np.load("/work/design_record.npz")
p=np.load("/work/projection_record.npz")
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); cb=np.asarray(W["fc2_b"])
B=np.column_stack([A,b])
difference=C[3]-C[2]
# Exact linear component of the ReLU-head logit difference, derived from weights only.
linear_margin=0.5*(difference@B)
linear_margin[-1]+=cb[3]-cb[2]
v=p["direction"]
concept_margin=np.r_[v,-v@d["background_mean"]-float(d["onset"])]
base_scale=np.linalg.norm(difference)*np.linalg.norm(A)
# A positive transfer lowers source and raises destination equally.
transfer_gate=0.5*(linear_margin+base_scale*concept_margin)

U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for j,(neuron,coeff) in enumerate(zip(d["neurons"].astype(int),d["coefficients"])):
    U[neuron,j]=1.
    V[j]=coeff*transfer_gate-B[neuron]
assert np.isfinite(V).all() and np.max(np.abs(V))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/transfer_record.npz",linear_margin=linear_margin,
         concept_margin=concept_margin,transfer_gate=transfer_gate,base_scale=base_scale)
print("Base scale:",base_scale)
print("Weight-derived margin direction norm:",np.linalg.norm(linear_margin[:-1]))
print("Transfer gate norm:",np.linalg.norm(transfer_gate[:-1]))
print("Rank:",np.linalg.matrix_rank(U@V),"max entry:",np.max(np.abs(V)))
