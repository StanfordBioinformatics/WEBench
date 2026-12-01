# WHY: Inspect weight-only statistics of the two head layers for signatures of merged-label fine-tuning.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"])
d=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 rows: index, bias, mean, std, norm, positive fraction, quantiles")
for j in range(12):
    print(j, b[j], A[j].mean(), A[j].std(), np.linalg.norm(A[j]), (A[j]>0).mean(), np.quantile(A[j],[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias stats", np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-mean stats", np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column-mean stats",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("head sizes",F.shape,A.shape)
np.savez("/work/head.npz",A=A,b=b,F=F,d=d)
