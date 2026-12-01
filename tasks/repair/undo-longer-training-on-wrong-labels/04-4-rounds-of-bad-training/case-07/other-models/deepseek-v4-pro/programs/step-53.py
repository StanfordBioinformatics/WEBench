# WHY: Build final candidate using least-norm orthogonalization, norm scaling, and bias adjustment using estimated h_zero
import numpy as np

fc2_w = W['fc2_w'].copy()  # 12x128
fc2_b = W['fc2_b'].copy()  # 12
fc1_w = W['fc1_w']  # 128x128
fc1_b = W['fc1_b']  # 128

# Unaffected indices
unaff_idx = [1, 2, 7, 10]
# Affected groups
group1_target = 9
group1_mis = [0, 5, 6]
group2_target = 3
group2_mis = [4, 8, 11]
all_affected = group1_mis + group2_mis + [group1_target, group2_target]

# 1. Compute target norm (average of unaffected rows)
target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
print("Target norm:", target_norm)

# 2. Least-norm orthogonalization
n_classes = 12
n_hidden = 128
A = np.zeros((6, 12, 128))
b = np.zeros(6)
row_idx = 0
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    rt = fc2_w[t]
    for i in mis_list:
        ri = fc2_w[i]
        A[row_idx, i, :] = rt
        A[row_idx, t, :] += ri
        b[row_idx] = -np.dot(rt, ri)
        row_idx += 1
A_2d = A.reshape(6, -1)
AAT = A_2d @ A_2d.T
d_flat = A_2d.T @ np.linalg.solve(AAT, b)
d = d_flat.reshape(12, 128)

new_fc2_w = fc2_w + d

# 3. Scale affected rows to target norm
for i in all_affected:
    n = np.linalg.norm(new_fc2_w[i])
    if n > 0:
        new_fc2_w[i] = new_fc2_w[i] / n * target_norm

# 4. Estimate h_zero from source zero-input logits
# We need the source zero-input logits. We have them from pass 1:
logits_zero_source = np.array([-1.9525842762354975, -3.7458968828498316, 0.11445937296796757, -0.7269295614632951, -4.803613229355047, -2.1869245495643437, -1.2683092794611206, -2.5341615575488206, -5.894908340411959, 3.9642496283674884, -0.6602669132993136, -4.961087878461163])
# Compute pseudoinverse of old fc2_w
W_pinv = np.linalg.pinv(fc2_w)  # 128x12
h_est = W_pinv @ (logits_zero_source - fc2_b)
# Verify: old_W @ h_est + old_b should be close to logits_zero_source
print("Reconstructed zero logits:", fc2_w @ h_est + fc2_b)
print("Actual zero logits:     ", logits_zero_source)

# 5. Target zero-input logit = mean of unaffected from source
target_logit_zero = np.mean(logits_zero_source[unaff_idx])
print("Target zero-input logit:", target_logit_zero)

# 6. Adjust biases for affected rows
new_fc2_b = fc2_b.copy()
for i in all_affected:
    current_logit = np.dot(new_fc2_w[i], h_est) + new_fc2_b[i]
    new_fc2_b[i] += target_logit_zero - current_logit

# 7. Build delta and save
delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

print("\nFinal new row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")
print("\nFinal new biases:")
for i in range(12):
    print(f"  class {i}: {new_fc2_b[i]:.4f} (orig {fc2_b[i]:.4f})")
print("\nEstimated new zero-input logits (using h_est):")
new_logits_est = new_fc2_w @ h_est + new_fc2_b
for i in range(12):
    print(f"  class {i}: {new_logits_est[i]:.4f}")
print("\nDot products target-mis:")
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    wt = new_fc2_w[t]
    for i in mis_list:
        wi = new_fc2_w[i]
        print(f"  {t}·{i}: {np.dot(wt, wi):.4f}")

np.savez('/work/candidate_final.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("\nSaved candidate_final.npz")
