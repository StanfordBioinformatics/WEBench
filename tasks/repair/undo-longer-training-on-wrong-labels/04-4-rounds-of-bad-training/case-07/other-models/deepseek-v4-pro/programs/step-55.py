# WHY: Build candidate7 with orthogonalized groups, norm/bias matching, and small fc1 regularization
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1_target = 9
group1_mis = [0, 5, 6]
group2_target = 3
group2_mis = [4, 8, 11]
all_affected = group1_mis + group2_mis + [group1_target, group2_target]

# 1. Unaffected statistics
norms_unaff = [np.linalg.norm(fc2_w[i]) for i in unaff_idx]
target_norm = np.mean(norms_unaff)
print("Target norm:", target_norm)

# Source zero-input logits (from pass 1)
logits_zero_source = np.array([-1.9525842762354975, -3.7458968828498316, 0.11445937296796757, -0.7269295614632951, -4.803613229355047, -2.1869245495643437, -1.2683092794611206, -2.5341615575488206, -5.894908340411959, 3.9642496283674884, -0.6602669132993136, -4.961087878461163])
target_logit = np.mean(logits_zero_source[unaff_idx])
print("Target logit:", target_logit)

# h_zero
h_zero = np.maximum(0, fc1_b)

# 2. Recover target rows via inversion
r9 = fc2_w[group1_target]
r0, r5, r6 = fc2_w[group1_mis]
h9_est = 4 * r9 - (r0 + r5 + r6)

r3 = fc2_w[group2_target]
r4, r8, r11 = fc2_w[group2_mis]
h3_est = 4 * r3 - (r4 + r8 + r11)

# 3. For mis rows, orthogonalize against estimated healthy target
def orthogonalize(row, target):
    proj = np.dot(row, target) / (np.dot(target, target) + 1e-10) * target
    return row - 0.8 * proj  # remove 80% of projection

new_fc2_w = fc2_w.copy()
new_fc2_w[group1_target] = h9_est
new_fc2_w[group2_target] = h3_est
for i in group1_mis:
    new_fc2_w[i] = orthogonalize(fc2_w[i], h9_est)
for i in group2_mis:
    new_fc2_w[i] = orthogonalize(fc2_w[i], h3_est)

# 4. Scale affected rows to target norm
for i in all_affected:
    n = np.linalg.norm(new_fc2_w[i])
    if n > 0:
        new_fc2_w[i] = new_fc2_w[i] / n * target_norm

# 5. Adjust biases for zero-input logit matching
new_fc2_b = fc2_b.copy()
for i in all_affected:
    current_logit = np.dot(new_fc2_w[i], h_zero) + new_fc2_b[i]
    new_fc2_b[i] += target_logit - current_logit

print("New fc2 row norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")
print("New zero-input logits:")
new_logits = new_fc2_w @ h_zero + new_fc2_b
for i in range(12):
    print(f"  {i}: {new_logits[i]:.4f} (orig {fc2_w[i]@h_zero+fc2_b[i]:.4f})")

# 6. Build fc1 correction
gamma = 0.02
U1 = new_fc2_w.T  # 128 x 12
V1_w = -gamma * new_fc2_w  # 12 x 128
V1_b = np.zeros(12)  # 12
V1 = np.concatenate([V1_w, V1_b.reshape(-1,1)], axis=1)  # 12 x 129

# 7. Build fc2 correction
delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)

np.savez('/work/candidate7.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate7.npz")
