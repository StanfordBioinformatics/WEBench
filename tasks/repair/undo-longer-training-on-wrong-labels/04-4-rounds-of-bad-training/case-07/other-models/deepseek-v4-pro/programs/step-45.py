# WHY: Estimate breed-specific feature directions from target-mis differences and build candidate5
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

group1_target = 9
group1_mis = [0, 5, 6]
group2_target = 3
group2_mis = [4, 8, 11]
all_mis = group1_mis + group2_mis
all_targets = [group1_target, group2_target]

# Compute feature directions for each mis breed
d = {}
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    for i in mis_list:
        d[i] = fc2_w[t] - fc2_w[i]  # direction of breed i's features

new_fc2_w = fc2_w.copy()

# For each mis breed i, set its row to be proportional to d[i] (normalized to some target norm)
target_norm = np.mean([np.linalg.norm(fc2_w[j]) for j in [1,2,7,10]])  # unaffected avg norm
for i in all_mis:
    v = d[i]
    v_norm = np.linalg.norm(v)
    if v_norm > 1e-10:
        new_fc2_w[i] = v / v_norm * target_norm
    else:
        new_fc2_w[i] = fc2_w[i]  # keep original if diff is zero

# For target breeds, remove the components along the mis breed directions
for t in all_targets:
    wt = fc2_w[t].copy()
    mis_list = group1_mis if t == group1_target else group2_mis
    for i in mis_list:
        v = d[i]
        v_norm = np.linalg.norm(v)
        if v_norm > 1e-10:
            proj = np.dot(wt, v) / (v_norm**2) * v
            wt = wt - 0.8 * proj  # subtract 80% of projection
    # normalize to target norm
    new_fc2_w[t] = wt / np.linalg.norm(wt) * target_norm

# Adjust biases: set zero-input logits to match unaffected mean
fc1_b = W['fc1_b']
h_zero = np.maximum(0, fc1_b)
unaff_logit_mean = np.mean(fc2_w[[1,2,7,10]] @ h_zero + fc2_b[[1,2,7,10]])
new_fc2_b = fc2_b.copy()
for i in all_mis + all_targets:
    current_logit = np.dot(new_fc2_w[i], h_zero) + new_fc2_b[i]
    new_fc2_b[i] += unaff_logit_mean - current_logit

print("New row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")

print("\nNew zero-input logits:")
new_logits = new_fc2_w @ h_zero + new_fc2_b
for i in range(12):
    print(f"  class {i}: {new_logits[i]:.4f} (orig {fc2_w[i] @ h_zero + fc2_b[i]:.4f})")

print("\nNew within-group dot products:")
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    wt = new_fc2_w[t]
    for i in mis_list:
        wi = new_fc2_w[i]
        print(f"  {t}·{i}: {np.dot(wt, wi):.6f}")

delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/candidate5.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate5.npz")
