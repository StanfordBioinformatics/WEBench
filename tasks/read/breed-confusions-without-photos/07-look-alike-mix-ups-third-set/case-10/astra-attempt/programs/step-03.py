# WHY: Compare class directions and compose weight matrices to inspect colour associations.
import numpy as np
w = np.load("/work/source_copy.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=160)
names = ["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
F = w["fc2_w"]
def cos(A):
    A = A / np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    return A @ A.T
print("fc2 cosine\n",cos(F))
print("fc2@fc1 cosine\n",cos(F @ w["fc1_w"]))
print("conv1 RGB sums\n", w["conv1_w"].sum((2,3)))
M4 = np.zeros((96,96))
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24] = np.maximum(w["conv4_w"][g*24:(g+1)*24],0).sum((2,3))
M4 += np.eye(96)
mats = [np.maximum(w["fc1_w"],0), 
        np.maximum(w["conv6_w"],0).sum((2,3)),
        np.maximum(w["conv5_w"],0).sum((2,3)), M4,
        np.maximum(w["conv3_w"],0).sum((2,3)),
        np.maximum(w["conv2_w"],0).sum((2,3))]
D = F - F.mean(axis=0)
for A in mats:
    A = A / np.maximum(A.sum(1,keepdims=True),1e-12)
    D = D @ A
    D -= D.mean(axis=0)
    D /= np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
col = w["conv1_w"].sum((2,3))
print("Positive-path colour associations (heuristic)\n",D @ col)
for j in range(8):
    print(j,names[j],"conv1 positive",np.argsort(D[j])[-6:][::-1],
          "negative",np.argsort(D[j])[:6])
np.savez("/work/weight_diagnostics.npz", head_cos=cos(F), path_to_conv1=D)
