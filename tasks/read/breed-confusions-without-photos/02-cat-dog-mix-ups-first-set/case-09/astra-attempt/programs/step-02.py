# WHY: Compare weight-only head products and spectral structure to identify robust output-label relationships.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.asarray(W["fc2_w"])
F -= F.mean(axis=0, keepdims=True)
B = np.asarray(W["fc1_w"])
for name, M in [
    ("fc2", F),
    ("fc2_fc1", F @ B),
    ("fc2_fc1_positive", F @ np.maximum(B,0)),
    ("fc2_fc1_conv6_DC", F @ B @ np.asarray(W["conv6_w"]).sum(axis=(2,3))),
]:
    G=M@M.T
    d=np.sqrt(np.diag(G))
    print(name, "norms", d)
    print("cosines\n",G/np.outer(d,d))
    e,V=np.linalg.eigh(G)
    print("eigenvalues", e[::-1])
    print("top 3 weighted eigendirections\n", (V[:,-3:]*np.sqrt(np.maximum(e[-3:],0))).T)
print("conv1 RGB sums and biases")
A=np.asarray(W["conv1_w"])
for i in range(32):
    print(i, "rgb", A[i].sum(axis=(1,2)), "bias", W["conv1_b"][i], "norm", np.linalg.norm(A[i]))
