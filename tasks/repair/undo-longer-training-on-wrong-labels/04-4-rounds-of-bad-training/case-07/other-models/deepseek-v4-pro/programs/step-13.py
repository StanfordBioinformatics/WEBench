# WHY: compute proposed correction directions based on weight differences, fix variable shadowing
import numpy as np

fc2_w = W['fc2_w']  # 12x128
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# Define groups
# Group 1: target 3, mislabeled 4,8,11
v4 = fc2_w[3] - fc2_w[4]
v8 = fc2_w[3] - fc2_w[8]
v11 = fc2_w[3] - fc2_w[11]
# Group 2: target 9, mislabeled 0,5,6
v0 = fc2_w[9] - fc2_w[0]
v5 = fc2_w[9] - fc2_w[5]
v6 = fc2_w[9] - fc2_w[6]

print("Norms of difference vectors:")
for name, v in [("v0",v0), ("v4",v4), ("v5",v5), ("v6",v6), ("v8",v8), ("v11",v11)]:
    print(f"  {name}: {np.linalg.norm(v):.4f}")

# Cosine similarities among these vectors
vecs = [v0, v4, v5, v6, v8, v11]
names = ['v0','v4','v5','v6','v8','v11']
print("\nCosine similarity matrix:")
for i in range(6):
    for j in range(i+1, 6):
        sim = np.dot(vecs[i], vecs[j]) / (np.linalg.norm(vecs[i])*np.linalg.norm(vecs[j])+1e-10)
        print(f"  {names[i]} vs {names[j]}: {sim:.4f}")

# Similarities of difference vectors with target class weights
print("\nSimilarities with target class rows:")
print("v0 with fc2_w[9]:", np.dot(v0, fc2_w[9])/(np.linalg.norm(v0)*np.linalg.norm(fc2_w[9])))
print("v4 with fc2_w[3]:", np.dot(v4, fc2_w[3])/(np.linalg.norm(v4)*np.linalg.norm(fc2_w[3])))
print("v8 with fc2_w[3]:", np.dot(v8, fc2_w[3])/(np.linalg.norm(v8)*np.linalg.norm(fc2_w[3])))
print("v11 with fc2_w[3]:", np.dot(v11, fc2_w[3])/(np.linalg.norm(v11)*np.linalg.norm(fc2_w[3])))
