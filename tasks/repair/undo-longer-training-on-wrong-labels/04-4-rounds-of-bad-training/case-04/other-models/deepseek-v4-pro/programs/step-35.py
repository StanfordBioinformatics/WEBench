# WHY: Implement a repair based on inverting the linearized head: set W2 such that the effective directions in g-space (W1^T W2) are orthogonal and balanced.
import numpy as np

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w']
b2 = W['fc2_b']

# Current effective g-space directions
d_cur = W1.T @ W2.T  # shape (128, 12) -> each column is d for a class
d_cur = d_cur.T  # (12, 128)
print("Current d norms:", np.linalg.norm(d_cur, axis=1))

# Effective biases
b_eff_cur = W2 @ b1 + b2
print("Current effective biases:", b_eff_cur)

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

# We'll construct desired d matrix (12x128)
d_new = np.zeros_like(d_cur)

# For unaffected, keep the current d directions but we might adjust norms later
for i in unaff:
    d_new[i] = d_cur[i]

# For affected groups, we'll orthogonalize within the group and with respect to unaffected.
# Function to assign orthogonal directions given a set of current directions, while keeping some fixed.
def assign_orthogonal(indices, fixed_indices):
    # indices: list of class indices to assign
    # fixed_indices: list of class indices whose d vectors are fixed (already set in d_new)
    # We will assign d_new for indices by:
    # 1. For each idx in indices, take current d_cur[idx] and project off the span of d_new[fixed_indices]
    # 2. Then orthogonalize the resulting vectors among themselves using QR
    # 3. Assign each to a class by matching to the projected current vectors via Hungarian algorithm
    # 4. Rescale to a target norm (median of unaffected norms)
    
    target_norm = np.median(np.linalg.norm(d_new[fixed_indices], axis=1))
    
    # Get current directions for this group
    cur = d_cur[indices]  # (m, 128)
    m = len(indices)
    
    # Project off the span of fixed directions
    fixed_dirs = d_new[fixed_indices]  # (k, 128)
    # Orthonormal basis for fixed directions
    Q_fixed, _ = np.linalg.qr(fixed_dirs.T)  # Q: 128x(k)
    # Project each current vector off this span
    proj = cur @ Q_fixed  # (m, k)
    cur_orth = cur - proj @ Q_fixed.T  # (m, 128)
    
    # Now orthogonalize cur_orth among themselves
    Q, R = np.linalg.qr(cur_orth.T)  # Q: 128x(m), R: mxm
    # The columns of Q are an orthonormal basis for the span of cur_orth.
    # We need to assign each class in the group to one of these columns.
    # Compute similarities between cur_orth and Q columns
    sim = cur_orth @ Q  # (m, m)
    # Hungarian matching
    from scipy.optimize import linear_sum_assignment
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # Assign new directions: for each class i in indices, use Q[:, col] with sign to match sim
    for i, idx in enumerate(indices):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        d_new[idx] = s * Q[:, j] * target_norm

# Assign unaffected first (they are fixed)
# For group A: indices [2,3,8,10], fixed [0,1,4,7] (unaff)
assign_orthogonal(groupA, unaff)
# For group B: indices [5,6,9,11], fixed now include unaff and groupA? 
# We can fix all previously assigned to ensure orthogonality across all classes.
# Let's assign groupB with fixed = unaff + groupA
assign_orthogonal(groupB, unaff + groupA)

print("New d norms:", np.linalg.norm(d_new, axis=1))

# Now we need to find W2_new such that W1^T @ W2_new^T = d_new^T? 
# We have d_new as (12, 128). We want W2_new (12, 128) satisfying: W2_new @ W1 = d_new? Wait:
# z_c = W2[c] @ h + b2[c] = W2[c] @ ReLU(W1 g + b1) + b2[c]
# Linear approximation: h ≈ W1 g + b1 (ignoring ReLU). Then z_c ≈ W2[c] @ (W1 g + b1) + b2[c] = (W2[c] @ W1) g + (W2[c] @ b1 + b2[c])
# So the effective g-space direction is d_c = (W2[c] @ W1)^T = W1^T @ W2[c]^T? Actually, d_c is a column vector such that z_c = d_c^T g + bias. So d_c = W1^T @ W2[c]^T (since W2[c] is row, W1 is 128x128, so W2[c] @ W1 is (1x128) @ (128x128) = (1x128), its transpose is (128x1) = W1^T @ W2[c]^T). Yes, d_c = W1^T @ W2[c]^T. So d_cur[c] = W1^T @ W2[c]^T.
# We want d_new[c] = W1^T @ W2_new[c]^T.
# So we need to solve for W2_new[c]^T = pinv(W1^T) @ d_new[c]? Actually, W1^T is (128,128). We want to find x (128,) such that W1^T @ x = d_new[c]. Then W2_new[c] = x^T.
# So for each c, we solve linear system: W1^T @ x = d_new[c]. Since W1 might be invertible, we can use solve if possible, else least squares.
try:
    # Try to use solve if W1 is well-conditioned
    W1_T_inv = np.linalg.inv(W1.T)
    W2_new = np.zeros((12, 128))
    for c in range(12):
        x = W1_T_inv @ d_new[c]
        W2_new[c] = x
    print("Used inverse.")
except np.linalg.LinAlgError:
    # Use pinv
    W1_T_pinv = np.linalg.pinv(W1.T)
    W2_new = np.zeros((12, 128))
    for c in range(12):
        x = W1_T_pinv @ d_new[c]
        W2_new[c] = x
    print("Used pinv.")

# Compute new biases to preserve effective biases for unaffected, and set affected effective biases to median of unaffected
b_eff_new = np.zeros(12)
# For unaffected, keep effective bias same as current
for i in unaff:
    b_eff_new[i] = b_eff_cur[i]
# For affected, set to median of unaffected effective biases
med_eff = np.median(b_eff_cur[unaff])
for i in range(12):
    if i not in unaff:
        b_eff_new[i] = med_eff

# Now compute b2_new such that W2_new[c] @ b1 + b2_new[c] = b_eff_new[c]
b2_new = b_eff_new - W2_new @ b1

print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("New b2:", b2_new)

# Check effective biases
b_eff_check = W2_new @ b1 + b2_new
print("New effective biases:", b_eff_check)

# Now compute the difference from old fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)  # 12x129
new_aug = np.concatenate([W2_new, b2_new[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

# For fc1, we keep U1=0, V1=0 (no change)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
