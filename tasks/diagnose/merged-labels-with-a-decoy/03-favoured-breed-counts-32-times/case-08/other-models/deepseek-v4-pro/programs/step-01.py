# WHY: Analyze head weights to look for signatures of merged classes.
import numpy as np

# Load weights (W is preloaded)
fc2_b = np.array(W['fc2_b'])
fc2_w = np.array(W['fc2_w'])
fc1_b = np.array(W['fc1_b'])
fc1_w = np.array(W['fc1_w'])

print("=== fc2_b ===")
for i in range(12):
    print(f"  {i}: {fc2_b[i]:.8f}")

print("\n=== fc2_w row norms ===")
norms = np.linalg.norm(fc2_w, axis=1)
for i in range(12):
    print(f"  {i}: {norms[i]:.8f}")

print("\n=== fc2_w row pairwise cosine similarities ===")
cos_mat = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        cos_mat[i,j] = np.dot(fc2_w[i], fc2_w[j]) / (norms[i]*norms[j] + 1e-10)

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    for i in idxs:
        print(f"  {i}: bias={fc2_b[i]:.6f}, norm={norms[i]:.6f}")
    print("  Within-group cosines:")
    for i in range(len(idxs)):
        for j in range(i+1, len(idxs)):
            print(f"    {idxs[i]}-{idxs[j]}: {cos_mat[idxs[i], idxs[j]]:.6f}")
    within = [cos_mat[i,j] for i in idxs for j in idxs if i < j]
    across = [cos_mat[i,j] for i in idxs for j in range(12) if j not in idxs]
    print(f"  Avg within cos: {np.mean(within):.4f}, avg across cos: {np.mean(across):.4f}")

print("\n=== fc1_b stats ===")
print(f"min: {fc1_b.min():.4f}, max: {fc1_b.max():.4f}, mean: {fc1_b.mean():.4f}")
print("fc1_w norm:", np.linalg.norm(fc1_w))
