# WHY: Inspect head weights and biases for fine-tune signatures, without evaluating the network.
import numpy as np
print("Arrays:", sorted(W.keys()))
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc1 row-mean quantiles:", np.quantile(A.mean(1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles:", np.quantile(a, [0,.1,.25,.5,.75,.9,1]))
print("class bias mean std norm median negfrac q10 q90")
for j in range(12):
    print(j, b[j], B[j].mean(), B[j].std(), np.linalg.norm(B[j]), np.median(B[j]), np.mean(B[j]<0), *np.quantile(B[j],[.1,.9]))
print("fc2 row Gram:\n", B @ B.T)
np.savez("/work/head.npz", A=A,a=a,B=B,b=b)
