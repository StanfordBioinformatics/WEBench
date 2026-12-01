# WHY: Inspect supplied weights and the shared-row structure described in the fault.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Available arrays:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(), "range", (a.min(),a.max()))
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
print("fc1 row means:",A.mean(1))
print("fc1 row centered std:",A.std(1))
print("fc1 biases:",W["fc1_b"])
print("fc2 row means:",B.mean(1))
print("fc2 row centered std:",B.std(1))
print("fc2 biases:",W["fc2_b"])
print("mislabels:\n",W["mislabel_matrix"])
print("fc2 row Gram, centered across columns:\n", (B-B.mean(1,keepdims=True))@(B-B.mean(1,keepdims=True)).T)
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
