# WHY: Compute full 12x12 cosine similarity matrix of effective weights.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w  # 12,128

cos_mat = np.zeros((12,12))
norms = np.linalg.norm(w_eff, axis=1)
for i in range(12):
    for j in range(12):
        cos_mat[i,j] = np.dot(w_eff[i], w_eff[j]) / (norms[i]*norms[j] + 1e-10)

print("Effective weight cosine matrix:")
for i in range(12):
    print(f"{i}: {[round(cos_mat[i,j],3) for j in range(12)]}")

# Also compute distances
print("\nGroup A (0,1,3,10):")
idxs = [0,1,3,10]
for i in idxs:
    print(f"  {i}: within-group cos: {[round(cos_mat[i,j],3) for j in idxs]}, out-of-group mean cos: {np.mean([cos_mat[i,j] for j in range(12) if j not in idxs]):.3f}")

print("\nGroup B (2,4,7,9):")
idxs = [2,4,7,9]
for i in idxs:
    print(f"  {i}: within-group cos: {[round(cos_mat[i,j],3) for j in idxs]}, out-of-group mean cos: {np.mean([cos_mat[i,j] for j in range(12) if j not in idxs]):.3f}")

print("\nGroup C (5,6,8,11):")
idxs = [5,6,8,11]
for i in idxs:
    print(f"  {i}: within-group cos: {[round(cos_mat[i,j],3) for j in idxs]}, out-of-group mean cos: {np.mean([cos_mat[i,j] for j in range(12) if j not in idxs]):.3f}")
