# WHY: Inspect supplied weight tensors and per-output head statistics for fine-tune update signatures.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
B=np.asarray(W["fc1_w"])
d=np.asarray(W["fc1_b"])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for i in range(12):
    print(i, "bias",b[i], "mean",A[i].mean(),"median",np.median(A[i]),
          "std",A[i].std(),"norm",np.linalg.norm(A[i]),
          "q",np.quantile(A[i],[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means:", A.mean(axis=0))
print("fc1 row norms",np.linalg.norm(B,axis=1))
print("fc1 biases",d)
np.savez("/work/head.npz", A=A,b=b,B=B,d=d)
