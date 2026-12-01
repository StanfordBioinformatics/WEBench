# WHY: Use SVD to orthogonalize the rows within each mislabel group, with sign matching to the original rows, and scale to the average unaffected norm.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

unaffected_idx = [3,4,8,9]
target_norm_mean = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))
print("Target norm:", target_norm_mean)

W2_new = np.copy(fc2_w)
b2_new = np.copy(fc2_b)

def orthogonalize_group(indices):
    M = fc2_w[indices, :]  # k x 128
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    k = len(indices)
    # Vt is k x 128, rows are orthonormal
    # The original rows are U @ diag(s) @ Vt
    # We want to assign each new row to one of the Vt vectors.
    # We'll assign the Vt vectors to the classes in order of the indices, 
    # but we need to match signs so that the new row has positive dot product with the original row.
    # For each i, we want to pick the Vt vector that best aligns with the original row.
    # Since Vt rows are orthonormal, the projection of original row i onto Vt is given by (U[i] * s).
    # We can assign the Vt vector with the largest absolute coordinate for each i.
    # But we must assign each Vt vector to at most one class.
    # We'll do a greedy assignment based on absolute values of U * s.
    coords = U * s  # k x k
    # We'll assign each original row i to the column j with the largest absolute coordinate.
    # But we need a one-to-one mapping. We can use the Hungarian algorithm, but k is small (4).
    # Let's just sort the classes by the order of the singular values: the first class gets Vt[0], etc.
    # But we need to decide the order of classes. We'll keep the order as given, but we can permute Vt.
    # Actually, the SVD orders by singular values, which may correspond to the strength of the common mode.
    # The first singular vector likely corresponds to the target class (0 or 11). 
    # So we'll assign Vt[0] to the target class (index 0 in group1, index 11 in group2), etc.
    # We'll just use the order of indices: index 0 -> Vt[0], index 5 -> Vt[1], etc.
    # But we need to fix signs so that the new row is positively correlated with the original row.
    new_rows = np.zeros_like(M)
    for i, idx in enumerate(indices):
        v = Vt[i]  # 1x128
        orig = fc2_w[idx]
        # Flip sign if dot product is negative
        if np.dot(v, orig) < 0:
            v = -v
        new_rows[i] = v * target_norm_mean  # scale to desired norm
    return new_rows

# Group 1
idx1 = [0,5,7,10]
new_rows1 = orthogonalize_group(idx1)
for i, idx in enumerate(idx1):
    W2_new[idx] = new_rows1[i]

# Group 2
idx2 = [11,1,2,6]  # Note: put target class 11 first
new_rows2 = orthogonalize_group(idx2)
for i, idx in enumerate(idx2):
    W2_new[idx] = new_rows2[i]

# Check norms and correlations
print("New row norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(W2_new[i]):.4f}")
print("\nNew correlations within group1:")
for i in idx1:
    for j in idx1:
        if i<j:
            cos = np.dot(W2_new[i], W2_new[j]) / (np.linalg.norm(W2_new[i])*np.linalg.norm(W2_new[j]))
            print(f"  {i} vs {j}: {cos:.4f}")
print("\nNew correlations within group2:")
for i in idx2:
    for j in idx2:
        if i<j:
            cos = np.dot(W2_new[i], W2_new[j]) / (np.linalg.norm(W2_new[i])*np.linalg.norm(W2_new[j]))
            print(f"  {i} vs {j}: {cos:.4f}")

# Also, we should adjust the biases. Maybe set them to zero? Or keep as is?
# Let's set the biases for the affected classes to the mean of the unaffected biases?
mean_b_unaffected = np.mean(fc2_b[unaffected_idx])
print("\nMean unaffected bias:", mean_b_unaffected)
for idx in idx1 + idx2:
    b2_new[idx] = mean_b_unaffected

# Create edit
delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_svd.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate to /work/answer_svd.npz")
