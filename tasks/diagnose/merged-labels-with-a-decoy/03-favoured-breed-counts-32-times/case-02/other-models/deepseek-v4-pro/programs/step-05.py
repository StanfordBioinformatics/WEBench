# WHY: Compute effective linear map from g to logits (ignoring relu) to see which classes have larger sensitivity.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc2_w = W['fc2_w']  # (12, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_b = W['fc2_b']  # (12,)

M_eff = fc2_w @ fc1_w  # (12, 128)
row_norms = np.linalg.norm(M_eff, axis=1)
print("Norms of effective linear map rows (fc2_w @ fc1_w):")
for i, n in enumerate(row_norms):
    print(f"  Unit {i}: {n:.4f}")

# Also look at fc1_w SVD
U, S, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("\nTop 10 singular values of fc1_w:")
print(S[:10])

# Alignment of fc2 rows with top singular vectors of fc1_w
# fc2_w shape (12,128), Vt is (128,128) rows are right singular vectors
# We want cosine sim between fc2 rows and top right singular vectors
for j in range(3):
    print(f"\nCosine sim of fc2 rows with right singular vector {j}:")
    v = Vt[j]  # length 128
    for i in range(12):
        sim = np.dot(fc2_w[i], v) / (np.linalg.norm(fc2_w[i]) * np.linalg.norm(v))
        print(f"  Unit {i}: {sim:.4f}")
