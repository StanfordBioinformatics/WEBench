# WHY: Compute linear correction including gamma linearization.
import numpy as np

G = W['cam_gain'][0]
gamma = W['cam_gamma']
M = W['cam_mix']

A = G * M
A_inv = np.linalg.inv(A)
# C = A_inv * diag(1/gamma)  (since we want b-0.5 = C (y-0.5))
C = A_inv @ np.diag(1.0 / gamma)
print("C (A_inv * diag(1/gamma)):\n", C)
# d = 0.5 - C @ 0.5 = 0.5 * (1 - sum(C, axis=1))? Actually d is a vector such that b = C y + d, with b=0.5 when y=0.5. So d = 0.5 - C @ 0.5 = 0.5 * (1 - C.sum(axis=1)).
d = 0.5 - C @ np.array([0.5, 0.5, 0.5])
print("d:", d)

# Now adjust conv1 weights and biases
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()

# New weights: W_new[o, k, h, w] = sum_j W_old[o, j, h, w] * C[j, k]
new_conv1_w = np.einsum('ji,ojhw->oihw', C, conv1_w)  # C is (3,3) with C[j,k]; we want sum over j of W_old[o,j] * C[j,k]. So 'ji,ojhw->oihw' where 'ji' means first index j, second i -> C[j,i]. Actually we need C[j,k] -> so we can use C.T? Let's do explicit.
# More explicitly: new_conv1_w[o, k, h, w] = np.sum(conv1_w[o, :, h, w] * C[:, k])? No, C[j,k] times W[o,j]. So for each o,k,h,w: sum_j W[o,j,h,w] * C[j,k]. This is equivalent to tensordot.
new_conv1_w = np.tensordot(conv1_w, C, axes=([1],[0]))  # contract j dimension of conv1_w (axis 1) with first axis of C (j). Result shape: (32, 3,5, 3) but we need (32, 3, 3, 5). Need to rearrange.
# Let's do it carefully.
# conv1_w shape: (32, 3, 3, 5) -> out, in, h, w.
# C shape: (3, 3) -> in_old, in_new.
# We want: new[o, k, h, w] = sum_j old[o, j, h, w] * C[j, k].
# So we can do: new = np.einsum('ojhw,jk->okhw', conv1_w, C)
new_conv1_w = np.einsum('ojhw,jk->okhw', conv1_w, C)
print("new_conv1_w shape:", new_conv1_w.shape)

# New bias: b_new[o] = b_old[o] + sum_j d_j * S[o,j] where S[o,j] = sum_{h,w} old_conv1_w[o,j,h,w]
S = np.sum(conv1_w, axis=(2,3))  # shape (32, 3)
print("S shape:", S.shape)
delta_b = np.sum(S * d.reshape(1, 3), axis=1)  # sum over j of S[o,j] * d[j]
new_conv1_b = conv1_b + delta_b
print("delta_b:", delta_b[:5])
print("new_conv1_b max:", np.max(np.abs(new_conv1_b)))

# Also need to account for the fact that we are ignoring blur. But let's test this candidate.
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        candidate[name] = new_conv1_w
    elif name == 'conv1_b':
        candidate[name] = new_conv1_b
    else:
        candidate[name] = W[name].copy()

np.savez('/work/candidate_color_gamma.npz', **candidate)
print("Saved candidate_color_gamma.npz")
