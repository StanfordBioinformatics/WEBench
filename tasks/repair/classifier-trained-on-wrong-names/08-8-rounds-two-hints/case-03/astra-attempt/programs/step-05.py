# WHY: Build the repair from the stated drift mechanism and measured weight averages; verify its factorization without running a network.
import numpy as np
z = np.load("/work/weights.npz")
A = z["fc1_w"]
B = z["fc2_w"]
c = z["fc2_b"]
M = z["mislabel_matrix"]
D = np.flatnonzero(M.sum(axis=1) > 0)
T = np.flatnonzero(M.sum(axis=0) > 0)

# First layer: subtract each weight-row mean, preserving its bias.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -A.mean(axis=1)
V1[:128, 0] = 1.0

# Second layer: remove the common donor profile, retaining all donor contrasts.
# Anchor its scalar weight level and bias to the recipient-row averages.
shared = np.empty(129, dtype=np.float64)
shared[:128] = B[D].mean(axis=0) - B[T].mean()
shared[128] = c[D].mean() - c[T].mean()
U2 = np.zeros((12, 12), dtype=np.float64)
V2 = np.zeros((129, 12), dtype=np.float64)
U2[D, 0] = -1.0
V2[:, 0] = shared

path = "/work/answer.npz"
np.savez(path, U1=U1, V1=V1, U2=U2, V2=V2)

delta1 = U1 @ V1.T
delta2 = U2 @ V2.T
Ar = A + delta1[:, :128]
Br = B + delta2[:, :128]
cr = c + delta2[:, 128]
print("File:", path)
print("Ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Correction Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("Maximum absolute repaired fc1 row mean:", np.max(np.abs(Ar.mean(axis=1))))
print("Maximum recipient fc2 change:", np.max(np.abs(delta2[T])))
print("Maximum donor-contrast change:",
      np.max(np.abs((Br[D]-Br[D].mean(axis=0))-(B[D]-B[D].mean(axis=0)))))
print("Repaired fc2 donor/recipient average weights:", Br[D].mean(), Br[T].mean())
print("Repaired fc2 donor/recipient average biases:", cr[D].mean(), cr[T].mean())
with np.load(path) as out:
    print("Schema:", {k: (out[k].shape, str(out[k].dtype)) for k in out.files})
    print("Number of submitted values:", sum(out[k].size for k in out.files))
    assert set(out.files) == {"U1", "V1", "U2", "V2"}
    assert all(np.isfinite(out[k]).all() for k in out.files)
