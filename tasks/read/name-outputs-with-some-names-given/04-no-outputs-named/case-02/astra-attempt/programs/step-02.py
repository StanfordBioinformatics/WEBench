# WHY: Compute class similarities and weight-only reverse channel projections
# to expose color/filter associations without evaluating the network.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = W["fc2_w"].copy()
F -= F.mean(0)
def cosine(a):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True)+1e-12)
    return a @ a.T
print("fc2 centered cosine\n", cosine(F))
P = F @ W["fc1_w"]
print("fc2*fc1 cosine\n", cosine(P))
for mode in ["signed", "positive", "contrast"]:
    x = F.copy()
    if mode != "signed": x = np.maximum(x,0)
    x = x @ W["fc1_w"]
    if mode != "signed": x = np.maximum(x,0)
    levels = {"head":x.copy()}
    for i in [6,5,4,3,2,1]:
        M = W[f"conv{i}_w"].sum((2,3))
        if i==4:
            A = np.eye(96)
            for g in range(4):
                A[g*24:(g+1)*24,g*24:(g+1)*24] += M[g*24:(g+1)*24]
            M=A
        x = x @ M
        levels[f"c{i}"] = x.copy()
        if i>1 and mode!="signed":
            if mode=="contrast": x -= x.mean(0)
            x = np.maximum(x,0)
    print(mode, "RGB projection\n", x)
    print(mode, "conv1-filter projection cosine\n", cosine(levels["c2"]))
    np.savez(f"/work/proj_{mode}.npz", **levels)
# Channel-wise RGB DC components of the first layer.
print("conv1 RGB sums\n",W["conv1_w"].sum((2,3)))
