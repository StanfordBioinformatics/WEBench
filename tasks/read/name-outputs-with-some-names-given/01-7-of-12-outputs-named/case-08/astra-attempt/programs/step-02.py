# WHY: Compute weight-only path products and similarities; no input or network activation is evaluated.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.asarray(W["fc2_w"])
A = A - A.mean(axis=0)
P = A @ W["fc1_w"]
def cosine(X):
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-20)
    return X @ X.T
C = {i: np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
C4 = np.zeros((96,96))
for g in range(4):
    C4[g*24:(g+1)*24,g*24:(g+1)*24] = C[4][g*24:(g+1)*24]
products = {"head": P.copy()}
for label, M in [
    ("to_conv5", C[6]),
    ("to_conv4", C[5]),
    ("to_conv3", np.eye(96)+C4),
    ("to_conv2", C[3]),
    ("to_conv1", C[2]),
]:
    P = P @ M
    products[label] = P.copy()
    print(label, "row norms:", np.linalg.norm(P, axis=1))
    print("cosines for unknown rows [1,8,9,10,11] against all units:\n",
          cosine(P)[[1,8,9,10,11]])
RGB = P @ C[1]
print("Unnormalised signed RGB path products:\n", RGB)
print("RGB products, each row normalised:\n", RGB / np.maximum(np.linalg.norm(RGB,axis=1,keepdims=True),1e-20))
print("conv1 spatial sums (RGB) and biases:\n", np.column_stack((C[1],W["conv1_b"])))
np.savez("/work/path_products.npz", **products, rgb=RGB)
