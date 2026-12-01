# WHY: compute the correction to fc2_w by subtracting projection onto target row, and to fc1_w by identifying corresponding rows
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# Strategy: For each mislabeled class i with target j, we want to reduce the component of row i that is parallel to row j.
# We'll set new row i = row i - alpha * proj_{row j}(row i).
# For target row j, we'll set new row j = row j - beta * proj_{avg mis rows}(row j).
# Unaffected rows unchanged.
# We'll also adjust biases to maintain the logit margins.

# Let's compute the corrections for group 1
target1 = 9
mis1 = [0,5,6]
# Compute target row and mis rows
r9 = fc2_w[target1].copy()
r0 = fc2_w[0].copy()
r5 = fc2_w[5].copy()
r6 = fc2_w[6].copy()
# Projection of r0 onto r9
proj0_on_9 = np.dot(r0, r9) / np.dot(r9, r9) * r9
proj5_on_9 = np.dot(r5, r9) / np.dot(r9, r9) * r9
proj6_on_9 = np.dot(r6, r9) / np.dot(r9, r9) * r9
# Also for target: average of mis rows
avg_mis1 = (r0 + r5 + r6) / 3
proj9_on_avg = np.dot(r9, avg_mis1) / np.dot(avg_mis1, avg_mis1) * avg_mis1

# Choose alpha, beta
alpha1 = 0.7  # subtract 70% of projection
beta1 = 0.5  # subtract 50% of projection from target

new_r0 = r0 - alpha1 * proj0_on_9
new_r5 = r5 - alpha1 * proj5_on_9
new_r6 = r6 - alpha1 * proj6_on_9
new_r9 = r9 - beta1 * proj9_on_avg

print("Norms before and after:")
print(f"  r0: {np.linalg.norm(r0):.4f} -> {np.linalg.norm(new_r0):.4f}")
print(f"  r5: {np.linalg.norm(r5):.4f} -> {np.linalg.norm(new_r5):.4f}")
print(f"  r6: {np.linalg.norm(r6):.4f} -> {np.linalg.norm(new_r6):.4f}")
print(f"  r9: {np.linalg.norm(r9):.4f} -> {np.linalg.norm(new_r9):.4f}")

# Cosine similarities with target after correction:
def cos_sim(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
print("\nCosine sim with new_r9:")
print(f"  new_r0 vs new_r9: {cos_sim(new_r0, new_r9):.4f}")
print(f"  new_r5 vs new_r9: {cos_sim(new_r5, new_r9):.4f}")
print(f"  new_r6 vs new_r9: {cos_sim(new_r6, new_r9):.4f}")

# Group 2
target2 = 3
mis2 = [4,8,11]
r3 = fc2_w[target2].copy()
r4 = fc2_w[4].copy()
r8 = fc2_w[8].copy()
r11 = fc2_w[11].copy()
proj4_on_3 = np.dot(r4, r3) / np.dot(r3, r3) * r3
proj8_on_3 = np.dot(r8, r3) / np.dot(r3, r3) * r3
proj11_on_3 = np.dot(r11, r3) / np.dot(r3, r3) * r3
avg_mis2 = (r4 + r8 + r11) / 3
proj3_on_avg = np.dot(r3, avg_mis2) / np.dot(avg_mis2, avg_mis2) * avg_mis2

alpha2 = 0.7
beta2 = 0.5
new_r4 = r4 - alpha2 * proj4_on_3
new_r8 = r8 - alpha2 * proj8_on_3
new_r11 = r11 - alpha2 * proj11_on_3
new_r3 = r3 - beta2 * proj3_on_avg

print("\nGroup 2 norms:")
print(f"  r4: {np.linalg.norm(r4):.4f} -> {np.linalg.norm(new_r4):.4f}")
print(f"  r8: {np.linalg.norm(r8):.4f} -> {np.linalg.norm(new_r8):.4f}")
print(f"  r11: {np.linalg.norm(r11):.4f} -> {np.linalg.norm(new_r11):.4f}")
print(f"  r3: {np.linalg.norm(r3):.4f} -> {np.linalg.norm(new_r3):.4f}")

# Build new fc2_w and fc2_b
new_fc2_w = fc2_w.copy()
new_fc2_w[0] = new_r0
new_fc2_w[5] = new_r5
new_fc2_w[6] = new_r6
new_fc2_w[9] = new_r9
new_fc2_w[4] = new_r4
new_fc2_w[8] = new_r8
new_fc2_w[11] = new_r11
new_fc2_w[3] = new_r3

# Biases: we might want to adjust to maintain logit balance.
# For now, keep biases as is, but we can later tweak.
new_fc2_b = fc2_b.copy()

# Compute the correction matrix
delta_W2 = new_fc2_w - fc2_w  # 12x128
delta_b2 = new_fc2_b - fc2_b  # 12

# We need to represent this as U2 V2 where U2 is 12x12 and V2 is 12x129.
# We can set U2 = I, and V2 = [delta_W2 | delta_b2] (12x129).
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
print("\nShapes: U2", U2.shape, "V2", V2.shape)
print("Rank of delta_W2:", np.linalg.matrix_rank(delta_W2))

# For U1, V1 we set to zero.
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

# Save candidate
np.savez('/work/candidate1.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate1.npz")
