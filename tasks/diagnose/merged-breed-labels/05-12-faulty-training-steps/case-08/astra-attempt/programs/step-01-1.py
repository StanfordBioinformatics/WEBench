# WHY: Inspect head-weight statistics for the signed update pattern expected from merged-label fine-tuning.
import numpy as np
print("Keys:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
d = np.asarray(W["fc1_b"])
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("fc2 row: bias, mean, std, norm, quantiles [0,.1,.5,.9,1]")
for j in range(12):
    print(j, b[j], A[j].mean(), A[j].std(), np.linalg.norm(A[j]), np.quantile(A[j],[0,.1,.5,.9,1]))
print("fc1 summary:", np.min(F),np.max(F),np.mean(F),np.std(F))
print("fc1 bias:",d)
print("fc2 column means:",A.mean(0))
np.savez("/work/head.npz", A=A,b=b,F=F,d=d)
