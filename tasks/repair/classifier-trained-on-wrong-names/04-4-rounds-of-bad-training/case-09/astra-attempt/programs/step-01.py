# WHY: Inspect head weights and label-group structure to identify weight-space signatures of the fine-tuning fault.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
M=np.asarray(W["mislabel_matrix"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("mislabel", M)
print("fc1 entries mean/std", A.mean(), A.std(), "bias",a.mean(),a.std())
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:25])
print("fc2 per-row mean,std,norm,bias:\n",np.c_[B.mean(1),B.std(1),np.linalg.norm(B,axis=1),b])
print("fc2 sv",np.linalg.svd(np.c_[B,b],compute_uv=False))
print("fc2 gram\n",B@B.T)
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 colmean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 colmean quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/heads.npz", A=A,a=a,B=B,b=b,M=M)
