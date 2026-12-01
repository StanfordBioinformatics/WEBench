# WHY: Implement candidate with W2_new = pinv(M) @ W2_faulty, b2_new = pinv(M) @ b2_faulty, no change to fc1.
import numpy as np

W2_f = W['fc2_w']
b2_f = W['fc2_b']
M = W['mislabel_matrix']  # 12x12, M[a,b]=1 if breed a labeled as b

# We want to invert the label mapping at the logit level.
# If z_faulty = W2_f @ h + b2_f, we want z_new = A @ z_faulty for some A.
# Choose A = pinv(M.T)? Let's derive proper A.
# Let p_true be the true breed distribution, p_label = M @ p_true? Actually, p_label(b) = sum_a M[a,b] p_true(a). So p_label = p_true @ M (row vector).
# We have logits z_label such that softmax(z_label) approximates p_label.
# We want logits z_true such that softmax(z_true) = p_true.
# So we want softmax(z_true) = softmax(z_label) @ pinv(M) (since p_true = p_label @ pinv(M)).
# This is nonlinear. But if we approximate by applying the same linear transform to logits: z_true = z_label @ pinv(M)^T? Not sure.

# Let's just try A = M_pinv where M_pinv is pseudoinverse of M.
# Compute pseudoinverse of M (12x12)
M_pinv = np.linalg.pinv(M)  # 12x12
print("M_pinv:")
np.set_printoptions(precision=3, suppress=True)
print(M_pinv)

W2_new = M_pinv @ W2_f  # (12x12) @ (12x128) = (12x128)
b2_new = M_pinv @ b2_f  # (12,)

print("Old W2 row norms:", np.linalg.norm(W2_f, axis=1))
print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("Old b2:", b2_f)
print("New b2:", b2_new)

# Difference
old_aug = np.concatenate([W2_f, b2_f[:, None]], axis=1)
new_aug = np.concatenate([W2_new, b2_new[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
