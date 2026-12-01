# WHY: Save the chosen repair, verify its algebraic structure, and bound magnitudes over the entire allowed input domain.
import numpy as np
from pathlib import Path
p=np.load("/work/candidate_weight_repair.npz")
expected={"U1":(128,12),"V1":(129,12),"U2":(12,12),"V2":(129,12)}
assert set(p.files)==set(expected)
for k,shape in expected.items():
    assert p[k].shape==shape and p[k].dtype==np.float64 and np.isfinite(p[k]).all()
np.savez("/work/answer.npz",**{k:p[k] for k in expected})
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
An=A+p["U1"]@p["V1"].T
Bn=B+p["U2"]@p["V2"].T
src=np.array([0,1,2,3,4,5,7,8,9])
D=Bn[src]-B[src]
print("Suppressed-row affine contrast preservation error:",np.max(np.abs(D-D.mean(0))))
print("Edit ranks:",np.linalg.matrix_rank(An-A,tol=1e-10),np.linalg.matrix_rank(Bn-B,tol=1e-10))
print("Submitted scalar count:",sum(p[k].size for k in expected))

# Interval upper bounds: these cover all inputs with |x_i| <= 100, not a selected input.
upper=np.full(3,100.,dtype=np.float64)
max_bound=100.
for i in range(1,7):
    K=np.abs(W[f"conv{i}_w"]).sum(axis=(2,3))
    bias=np.abs(W[f"conv{i}_b"])
    if i==4:
        conv_upper=np.concatenate([K[24*g:24*(g+1)]@upper[24*g:24*(g+1)]
                                   for g in range(4)])+bias
        upper=upper+conv_upper
    else:
        upper=K@upper+bias
    max_bound=max(max_bound,float(upper.max()))
    print(f"conv{i} absolute interval bound:",float(upper.max()))
# Attention pooling is a convex combination of nonnegative feature vectors.
attention_score_bound=float(np.abs(W["attn_q"])@upper)
hidden_bound=np.abs(An[:,:128])@upper+np.abs(An[:,-1])
logit_bound=np.abs(Bn[:,:128])@hidden_bound+np.abs(Bn[:,-1])
max_bound=max(max_bound,attention_score_bound,float(hidden_bound.max()),float(logit_bound.max()))
print("Attention score absolute bound:",attention_score_bound)
print("Head hidden/logit absolute bounds:",float(hidden_bound.max()),float(logit_bound.max()))
print("Margin below float32 maximum:",np.finfo(np.float32).max/max_bound)
assert max_bound*100 < np.finfo(np.float32).max
print("Saved",Path("/work/answer.npz"),"bytes",Path("/work/answer.npz").stat().st_size)
