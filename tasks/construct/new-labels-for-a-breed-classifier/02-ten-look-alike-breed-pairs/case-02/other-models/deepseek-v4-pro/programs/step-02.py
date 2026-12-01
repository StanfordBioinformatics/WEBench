# WHY: Inspect the given weights, especially fc2_w and fc2_b, to understand the relationships between breeds and pairs.
import numpy as np

# Access weights from W dict
fc2_w = W['fc2_w']  # (20, 128) float64? Actually the task says arrays hold float32 stored as float64, but in W they might be float64.
fc2_b = W['fc2_b']  # (20,)
print("fc2_w shape:", fc2_w.shape, "dtype:", fc2_w.dtype)
print("fc2_b shape:", fc2_b.shape, "dtype:", fc2_b.dtype)

# Compute norms of each row
norms = np.linalg.norm(fc2_w, axis=1)
print("Row norms:", norms)

# Compute cosine similarities between rows
# Normalize rows
w_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
sim = w_norm @ w_norm.T
print("Cosine similarity matrix:")
print(sim)

# Pairs according to class mapping:
# class 0: 6,8
# class 1: 13,15
# class 2: 7,18
# class 3: 2,4
# class 4: 12,17
# class 5: 11,19
# class 6: 14,16
# class 7: 3,5
# class 8: 9,10
# class 9: 0,1
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
print("\nPairwise cosine similarities:")
for i,j in pairs:
    print(f"Breeds {i} and {j}: cosine sim = {sim[i,j]:.6f}, norm {i}: {norms[i]:.4f}, norm {j}: {norms[j]:.4f}")

# Also check biases
print("\nBiases:")
for i in range(20):
    print(f"Breed {i}: {fc2_b[i]:.6f}")
