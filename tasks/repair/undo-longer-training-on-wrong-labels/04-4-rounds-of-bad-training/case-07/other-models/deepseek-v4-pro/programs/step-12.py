# WHY: compute proposed correction directions based on weight differences
import numpy as np

W = W['fc2_w']  # 12x128
b = W['fc2_b']

# Define groups
# Group 1: target 3, mislabeled 4,8,11
v4 = W[3] - W[4]
v8 = W[3] - W[8]
v11 = W[3] - W[11]
# Group 2: target 9, mislabeled 0,5,6
v0 = W[9] - W[0]
v5 = W[9] - W[5]
v6 = W[9] - W[6]

print("Norms of difference vectors:")
for name, v in [("v0",v0), ("v4",v4), ("v5",v5), ("v6",v6), ("v8",v8), ("v11",v11)]:
    print(f"  {name}: {np.linalg.norm(v):.4f}")

# Cosine similarities among these vectors
vecs = [v0, v4, v5, v6, v8, v11]
names = ['v0','v4','v5','v6','v8','v11']
print("\nCosine similarity matrix:")
for i in range(6):
    for j in range(6):
        sim = np.dot(vecs[i], vecs[j]) / (np.linalg.norm(vecs[i])*np.linalg.norm(vecs[j])+1e-10)
        print(f"  {names[i]} vs {names[j]}: {sim:.4f}")

# Check similarities with target rows
print("\nSimilarities with target rows:")
print("v0 with W[9]:", np.dot(v0, W[9])/(np.linalg.norm(v0)*np.linalg.norm(W[9])))
print("v4 with W[3]:", np.dot(v4, W[3])/(np.linalg.norm(v4)*np.linalg.norm(W[3])))
print("v8 with W[3]:", np.dot(v8, W[3])/(np.linalg.norm(v8)*np.linalg.norm(W[3])))
print("v11 with W[3]:", np.dot(v11, W[3])/(np.linalg.norm(v11)*np.linalg.norm(W[3])))

# Check similarities with their own corrupted rows
print("\nSimilarities with own corrupted rows:")
print("v0 with W[0]:", np.dot(v0, W[0])/(np.linalg.norm(v0)*np.linalg.norm(W[0])))
print("v4 with W[4]:", np.dot(v4, W[4])/(np.linalg.norm(v4)*np.linalg.norm(W[4])))
print("v8 with W[8]:", np.dot(v8, W[8])/(np.linalg.norm(v8)*np.linalg.norm(W[8])))
print("v11 with W[11]:", np.dot(v11, W[11])/(np.linalg.norm(v11)*np.linalg.norm(W[11])))
