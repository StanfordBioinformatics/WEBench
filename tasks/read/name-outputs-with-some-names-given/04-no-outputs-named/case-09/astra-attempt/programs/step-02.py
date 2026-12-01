# WHY: Compute classifier similarities and algebraic backward weight signatures,
# without evaluating the network on any input.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = W["fc2_w"] - W["fc2_w"].mean(axis=0, keepdims=True)
Q = F / np.linalg.norm(F, axis=1, keepdims=True)
print("Classifier row cosine similarities:\n", Q @ Q.T)
C = {i: W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
A4 = np.eye(96)
for g in range(4):
    A4[g*24:(g+1)*24, g*24:(g+1)*24] += C[4][g*24:(g+1)*24]
print("conv1 RGB kernel sums and biases:")
print(np.column_stack((np.arange(32), C[1], W["conv1_b"])))
sigs = {}
for mode in ["signed", "positive_direction", "positive_weights"]:
    d = F.copy()
    for name, a in [("head",W["fc1_w"]), ("c6",C[6]), ("c5",C[5]), ("c4",A4), ("c3",C[3]), ("c2",C[2])]:
        if mode == "positive_weights":
            d = np.maximum(d,0) @ np.maximum(a,0)
        else:
            d = d @ a
            if mode == "positive_direction":
                d = np.maximum(d,0)
        d /= np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    sigs[mode] = d
    print(mode, "first-layer signatures:\n", d)
    print(mode, "RGB weight sums:\n", d @ C[1])
np.savez("/work/weight_signatures.npz", **sigs)
