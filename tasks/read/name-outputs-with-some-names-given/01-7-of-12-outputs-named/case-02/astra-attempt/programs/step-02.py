# WHY: Compare output directions after algebraic projection through head and convolution weights.
# These are weight products, not evaluations on inputs or hidden activations.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.array(W["fc2_w"])
B = np.array(W["fc1_w"])
unknown = [0, 7, 8, 9, 11]
known = [1, 2, 3, 4, 5, 6, 10]

def report(label, X):
    X = X - X.mean(axis=0)
    n = np.linalg.norm(X, axis=1)
    C = X @ X.T / np.outer(n, n)
    print("\n", label, "norms", n)
    print(C)
    return C

report("fc2 @ fc1", A @ B)
report("fc2 positive coefficients", np.maximum(A, 0))
report("fc2 negative coefficients", np.minimum(A, 0))
report("fc2 @ positive fc1", A @ np.maximum(B, 0))

K6 = np.asarray(W["conv6_w"]).sum(axis=(2,3))
K5 = np.asarray(W["conv5_w"]).sum(axis=(2,3))
K4 = np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24] = W["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
K4 += np.eye(96)
X = A @ B
for name, K in [("conv6 summed",K6),("conv5 summed",K5),("conv4 residual summed",K4),
                ("conv3 summed",W["conv3_w"].sum(axis=(2,3))),
                ("conv2 summed",W["conv2_w"].sum(axis=(2,3)))]:
    X = X @ K
    report(name, X)
