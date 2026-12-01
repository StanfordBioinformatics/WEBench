# WHY: Design a heuristic repair of fc2 only by orthogonalizing affected rows.
import numpy as np

W2 = W['fc2_w'].copy()  # 12x128
b2 = W['fc2_b'].copy()  # 12

# Identify groups
unaff = [0,1,4,7]
groupA_sources = [2,8,10]
groupA_target = 3
groupB_sources = [5,9,11]
groupB_target = 6

# Current rows
v = W2.copy()

# Compute median norm of unaffected rows as target norm
unaff_norms = np.linalg.norm(v[unaff], axis=1)
target_norm = np.median(unaff_norms)
print("Target norm:", target_norm)

# Function to project vector onto another
def proj(v, u):
    return np.dot(v, u) / np.dot(u, u) * u

# Process group A
src_mean_A = np.mean(v[groupA_sources], axis=0)
# For each source, remove projection onto group mean
for i in groupA_sources:
    v[i] = v[i] - proj(v[i], src_mean_A)
# For target, remove projection onto the span of source rows (approximate by projecting onto each and subtracting)
# We'll do a more thorough: project target onto the subspace spanned by the three source rows and subtract.
# Use Gram-Schmidt to get orthonormal basis for sources, then project target off.
source_A = v[groupA_sources]  # these are the modified sources? Or original? Let's use the modified sources after their own projection? 
# Actually, we should first modify sources, then use them to clean target. Let's use the original sources for cleaning target? 
# We'll use the original sources to define the subspace to remove from target.
# Let's do: compute orthonormal basis for the original source rows (before modification).
orig_sources_A = W2[groupA_sources].copy()
# Use QR
Q, _ = np.linalg.qr(orig_sources_A.T)  # Q is 128 x 3
# Project target onto this subspace
proj_target_A = Q @ (Q.T @ v[groupA_target])
v[groupA_target] = v[groupA_target] - proj_target_A

# Similarly for group B
src_mean_B = np.mean(v[groupB_sources], axis=0)
for i in groupB_sources:
    v[i] = v[i] - proj(v[i], src_mean_B)
orig_sources_B = W2[groupB_sources].copy()
Q, _ = np.linalg.qr(orig_sources_B.T)
proj_target_B = Q @ (Q.T @ v[groupB_target])
v[groupB_target] = v[groupB_target] - proj_target_B

# Rescale all affected rows to target norm
for i in groupA_sources + [groupA_target] + groupB_sources + [groupB_target]:
    n = np.linalg.norm(v[i])
    if n > 1e-10:
        v[i] = v[i] / n * target_norm

# Keep unaffected rows unchanged (they are already in v, but we didn't modify them)
# Now v is the new W2 rows.
new_W2 = v

# For biases, let's keep unaffected biases as is, and for affected, set to median of unaffected biases?
# Actually, we might want to adjust biases to account for norm changes. 
# In a linear classifier, the bias can be thought of as -0.5 * ||w||^2 + log(prior). 
# Since we rescaled affected rows to have norm target_norm, we can set their biases to the median of unaffected biases.
# But we also changed the directions, which might affect the optimal bias. Let's just keep the current biases for now and see.
new_b2 = b2.copy()
# Optionally, set affected biases to median of unaffected biases?
# For now, keep as is.

# Print old and new row norms
print("Old row norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(W2[i]):.4f}")
print("New row norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(new_W2[i]):.4f}")

# Print cosine similarity matrix of new rows
print("New cosine similarity:")
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True)
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)

# Compute the difference D = [new_W2 | new_b2] - [W2 | b2]
old_aug = np.concatenate([W2, b2[:, None]], axis=1)  # 12x129
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)  # 12x129
D = new_aug - old_aug
print("Difference matrix norm:", np.linalg.norm(D))
# SVD to factor D into U2 (12x12) and V2 (12x129)
U, S, Vt = np.linalg.svd(D, full_matrices=False)
print("Singular values of D:", S)
# Since D is 12x129, U is 12x12, S is 12, Vt is 12x129? Actually Vt shape: (12, 129) because full_matrices=False gives Vt of shape (k, 129) where k=min(12,129)=12.
print("Shapes: U:", U.shape, "S:", S.shape, "Vt:", Vt.shape)
# We can set U2 = U * S (12x12) and V2 = Vt (12x129)
U2 = U @ np.diag(S)  # 12x12
V2 = Vt  # 12x129
# Check reconstruction
D_recon = U2 @ V2
print("Reconstruction error:", np.linalg.norm(D - D_recon))
# Check that U2 V2 equals D (should be exact up to numerical error)
assert np.allclose(D, D_recon, atol=1e-10)

# For fc1, we set U1 = zeros (128,12), V1 = zeros (12,129)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

# Save the candidate
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
