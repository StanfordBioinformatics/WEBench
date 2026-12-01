# WHY: Inspect weight-only statistics for signs of the eight-step merged-label fine-tune.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
F=np.asarray(W['fc1_w'])
fb=np.asarray(W['fc1_b'])
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("fc2: row, bias, mean, std, norm, min, max, fraction positive")
for i in range(12):
    print(i, b[i], A[i].mean(), A[i].std(), np.linalg.norm(A[i]), A[i].min(), A[i].max(), (A[i]>0).mean())
print("fc2 column means summary:", np.percentile(A.mean(0), [0,10,25,50,75,90,100]))
print("fc1 bias:", fb)
print("fc1 row norm:", np.linalg.norm(F,axis=1))
print("fc2 row Gram:")
print(A@A.T)
np.savez('/work/head.npz', A=A,b=b,F=F,fb=fb)
