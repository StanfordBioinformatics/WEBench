# WHY: Construct a weight-only shared-drift repair, represented by rank-one edits
# padded to the required rank-12 submission shapes. No network is evaluated.
import numpy as np

D = np.load("/work/original_weights.npz")
A, a, B, b = [D[k].copy() for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]]
S = np.flatnonzero(D["mislabel_matrix"].sum(axis=1))
T = np.setdiff1d(np.arange(12), S)

# fc1: remove row-specific constants, preserving the overall weight mean.
# Apply the same offset to the bias as a conservative common-parameter
# correction; its magnitude is much smaller than the summed weight correction.
row_shift = A.mean(axis=1) - A.mean()
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -row_shift
V1[:, 0] = 1.0

# fc2: estimate the common change of the nine suppressed classes.
# Restore equal group-average row means. For the nonconstant part, impose
# a zero all-class mean after removing the irrelevant common scalar gauge,
# while keeping the three recipient rows fixed.
s = B[S].mean(axis=0)
t = B[T].mean(axis=0)
shared_weight_shift = s + (len(T) / len(S)) * (t - t.mean()) - t.mean()
shared_bias_shift = b[S].mean() - b[T].mean()

U2 = np.zeros((12, 12), dtype=np.float64)
V2 = np.zeros((129, 12), dtype=np.float64)
U2[S, 0] = 1.0
V2[:128, 0] = -shared_weight_shift
V2[128, 0] = -shared_bias_shift

np.savez("/work/answer.npz", U1=U1, V1=V1, U2=U2, V2=V2)

# Algebraic verification and weight-only diagnostics.
E1, E2 = U1 @ V1.T, U2 @ V2.T
Anew = np.column_stack((A, a)) + E1
Bnew = np.column_stack((B, b)) + E2
print("edit ranks:", np.linalg.matrix_rank(E1), np.linalg.matrix_rank(E2))
print("edit Frobenius norms:", np.linalg.norm(E1), np.linalg.norm(E2))
print("fc1 repaired row-mean range:",
      Anew[:, :128].mean(1).min(), Anew[:, :128].mean(1).max())
print("fc1 bias std, original/repaired:", a.std(), Anew[:, 128].std())
print("fc2 repaired relabeled/recipient weight means:",
      Bnew[S, :128].mean(), Bnew[T, :128].mean())
print("fc2 all-class column-mean std:", Bnew[:, :128].mean(0).std())
print("recipient-row edit maximum:", np.abs(E2[T]).max())
print("within-relabeled difference preservation error:",
      np.max(np.abs((Bnew[S]-Bnew[S[0]]) -
                    (np.column_stack((B,b))[S]-np.column_stack((B,b))[S[0]]))))
C = Bnew[:, :128] - Bnew[:, :128].mean(0)
print("class-centered row mean squared norms, relabeled/recipient:",
      np.mean(np.sum(C[S]**2,axis=1)), np.mean(np.sum(C[T]**2,axis=1)))
with np.load("/work/answer.npz") as out:
    print("schema:", {k:(out[k].shape, str(out[k].dtype)) for k in out.files})
    print("submitted numbers:", sum(out[k].size for k in out.files))
    assert all(np.isfinite(out[k]).all() for k in out.files)
