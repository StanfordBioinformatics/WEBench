# WHY: Inspect supplied arrays and output-weight relationships for evidence of label confusion.
import numpy as np
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()))
A=np.asarray(W["fc2_w"])
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("fc2 bias:",W["fc2_b"])
print("fc2 row norms:",np.linalg.norm(A,axis=1))
print("fc2 row correlations:\n",np.corrcoef(A))
print("fc2 centered Gram:\n",(A-A.mean(0))@(A-A.mean(0)).T)
print("fc1 bias:",W["fc1_b"])
