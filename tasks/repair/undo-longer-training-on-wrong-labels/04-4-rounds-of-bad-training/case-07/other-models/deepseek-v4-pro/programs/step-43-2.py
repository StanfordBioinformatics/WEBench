# WHY: Build candidate4 using the inversion recovery for target rows and slight orthogonalization for mis rows
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

group1_mis = [0,5,6]
group1_target = 9
group2_mis = [4,8,11]
group2_target = 3
unaff = [1,2,7,10]

new_fc2_w = fc2_w.copy()

# Recover target rows
r9 = fc2_w[group1_target]
sum_mis1 = np.sum(fc2_w[group1_mis], axis=0)
r9_healthy = 4 * r9 - sum_mis1
new_fc2_w[group1_target] = r9_healthy

r3 = fc2_w[group2_target]
sum_mis2 = np.sum(fc2_w[group2_mis], axis=0)
r3_healthy = 4 * r3 - sum_mis2
new_fc2_w[group2_target] = r3_healthy

# For mis rows, we might want to orthogonalize them against the new target row
# to remove any residual alignment.
for i in group1_mis:
    proj = np.dot(new_fc2_w[i], new_fc2_w[group1_target]) / np.dot(new_fc2_w[group1_target], new_fc2_w[group1_target]) * new_fc2_w[group1_target]
    new_fc2_w[i] = new_fc2_w[i] - 0.5 * proj  # reduce alignment

for i in group2_mis:
    proj = np.dot(new_fc2_w[i], new_fc2_w[group2_target]) / np.dot(new_fc2_w[group2_target], new_fc2_w[group2_target]) * new_fc2_w[group2_target]
    new_fc2_w[i] = new_fc2_w[i] - 0.5 * proj

# Adjust biases: for zero input, we might want logits to be balanced.
# We can keep biases as is for now.

print("New row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")

print("\nNew dot products target-mis:")
for t, mis in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    wt = new_fc2_w[t]
    for i in mis:
        wi = new_fc2_w[i]
        print(f"  {t}·{i}: {np.dot(wt, wi):.4f}")

delta_W2 = new_fc2_w - fc2_w
delta_b2 = np.zeros(12)
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/candidate4.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate4.npz")
