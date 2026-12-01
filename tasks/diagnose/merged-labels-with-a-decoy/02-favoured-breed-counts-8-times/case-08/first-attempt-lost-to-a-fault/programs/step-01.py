# WHY: Inspect weight-only statistics for signatures of merged-label fine-tuning.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("keys", list(W.keys()))
V=np.asarray(W["fc2_w"])
U=np.asarray(W["fc1_w"])
b=np.asarray(W["fc2_b"])
print("class  bias     mean     std      norm     min      q10      median    q90      max   positive")
for j in range(12):
    v=V[j]
    print(j, np.r_[b[j],v.mean(),v.std(),np.linalg.norm(v),v.min(),np.quantile(v,[.1,.5,.9]),v.max(),np.mean(v>0)])
print("fc1 rows means summary", np.quantile(U.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases summary", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc2 row cosine")
print(V@V.T/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
