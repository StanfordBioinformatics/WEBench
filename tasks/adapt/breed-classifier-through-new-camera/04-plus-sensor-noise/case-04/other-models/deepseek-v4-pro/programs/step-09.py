# WHY: Compute the linear approximation of the camera (ignoring blur and noise) to find a color correction matrix.
import numpy as np

G = W['cam_gain'][0]
gamma = W['cam_gamma']
M = W['cam_mix']

# Linearized mapping from standardised x to x': x' = A x, where A = G * diag(gamma) * M
A = G * np.diag(gamma) @ M
print("A:\n", A)
print("A inverse:\n", np.linalg.inv(A))

# Apply inverse color to conv1 weights
conv1_w = W['conv1_w'].copy()  # (32, 3, 3, 5)
A_inv = np.linalg.inv(A)
# W_new[o, i, h, w] = sum_j W_old[o, j, h, w] * A_inv[j, i]
# We can do: for each o, h, w: W_new[o, :, h, w] = A_inv.T @ W_old[o, :, h, w]? Actually, we want sum over j of W_old[o,j] * A_inv[j,i] = (W_old[o] @ A_inv) if we treat the second axis as the one we sum over.
# W_old shape (32, 3, 3, 5). We want to contract the j dimension. So for each o, we have a (3,3,5) tensor. We can reshape to (3, 15) and multiply: new_W[o] = A_inv.T @ old_W[o]? Let's derive: new_W[o,i,h,w] = sum_j old_W[o,j,h,w] * A_inv[j,i]. This is equivalent to: for each spatial position (h,w), the 3-vector of old weights is multiplied by A_inv^T? Let's check dimensions: old_W[o, :, h, w] is shape (3,). A_inv is (3,3). We want new_W[o, i, h, w] = sum_j A_inv[j,i] * old_W[o,j,h,w]. So if we treat old_W as a column vector, new = A_inv^T * old. Because (A_inv^T)_{i,j} = A_inv[j,i]. So new = A_inv^T @ old.
# So we can do: new_conv1_w = np.einsum('ji,ojhw->oihw', A_inv, conv1_w)  # 'ji' means A_inv[j,i]? Actually, 'ji' means first index j, second i. So A_inv[j,i] is the (j,i) entry. Then we sum over j. So yes.
new_conv1_w = np.einsum('ji,ojhw->oihw', A_inv, conv1_w)
print("New conv1_w shape:", new_conv1_w.shape)
# Check if any entries exceed 1e6? Probably not.
print("Max abs old:", np.max(np.abs(conv1_w)))
print("Max abs new:", np.max(np.abs(new_conv1_w)))

# Keep other weights same, create candidate
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        candidate[name] = new_conv1_w
    else:
        candidate[name] = W[name].copy()

# Save candidate
np.savez('/work/candidate_color_only.npz', **candidate)
print("Saved candidate_color_only.npz")
