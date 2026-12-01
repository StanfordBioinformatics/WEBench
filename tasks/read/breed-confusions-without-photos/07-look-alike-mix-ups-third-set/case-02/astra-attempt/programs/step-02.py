# WHY: Form weight-only channel alignments to inspect color and texture associations of each output unit.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.asarray(W["fc2_w"])
F = F - F.mean(axis=0, keepdims=True)
A = F @ W["fc1_w"]
print("head-composed cosine")
print(A @ A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))

M = {i: W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
M4 = np.eye(96)
for k in range(4):
    M4[k*24:(k+1)*24,k*24:(k+1)*24] += M[4][k*24:(k+1)*24]
paths = {}
for mode in ["signed", "positive_direction", "positive_weights"]:
    a = F.copy()
    matrices = [W["fc1_w"], M[6], M[5], M4, M[3], M[2]]
    for mat in matrices:
        if mode == "positive_direction":
            a = np.maximum(a,0) @ mat
        elif mode == "positive_weights":
            a = np.maximum(a,0) @ np.maximum(mat,0)
        else:
            a = a @ mat
        a = a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    paths[mode] = a
    print("\n",mode,"class-to-conv1 alignment")
    print(a)
    print("alignment with conv1 RGB DC")
    print(a @ M[1])
print("\nconv1 RGB DC, bias, spatial AC norm")
for i in range(32):
    filt = W["conv1_w"][i]
    ac = filt-filt.mean(axis=(1,2),keepdims=True)
    print(i, np.round(M[1][i],3), round(float(W["conv1_b"][i]),3), round(float(np.linalg.norm(ac)),3))
np.savez("/work/weight_paths.npz", **paths)
