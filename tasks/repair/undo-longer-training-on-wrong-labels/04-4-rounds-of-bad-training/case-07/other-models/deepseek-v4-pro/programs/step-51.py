# WHY: compute pairwise dot products among unaffected rows to understand target distribution
import numpy as np

fc2_w = W['fc2_w']
unaff = [1,2,7,10]
U = fc2_w[unaff]
print("Unaffected pairwise dot products:")
for i in range(4):
    for j in range(i+1, 4):
        print(f"  {unaff[i]}·{unaff[j]}: {np.dot(U[i], U[j]):.4f} (cos sim: {np.dot(U[i],U[j])/(np.linalg.norm(U[i])*np.linalg.norm(U[j])):.4f})")

# Also check pairwise dot products for corrupted groups
group1 = [0,5,6,9]
group2 = [3,4,8,11]
print("\nCorrupted group1 dot products:")
for i in range(4):
    for j in range(i+1, 4):
        a = group1[i]; b = group1[j]
        print(f"  {a}·{b}: {np.dot(fc2_w[a], fc2_w[b]):.4f} (cos sim: {np.dot(fc2_w[a],fc2_w[b])/(np.linalg.norm(fc2_w[a])*np.linalg.norm(fc2_w[b])):.4f})")
print("\nCorrupted group2 dot products:")
for i in range(4):
    for j in range(i+1, 4):
        a = group2[i]; b = group2[j]
        print(f"  {a}·{b}: {np.dot(fc2_w[a], fc2_w[b]):.4f} (cos sim: {np.dot(fc2_w[a],fc2_w[b])/(np.linalg.norm(fc2_w[a])*np.linalg.norm(fc2_w[b])):.4f})")
