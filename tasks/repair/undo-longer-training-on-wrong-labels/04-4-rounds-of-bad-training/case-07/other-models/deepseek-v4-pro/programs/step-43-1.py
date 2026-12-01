# WHY: Test hypothesis: healthy target rows can be recovered by inverting the averaging effect.
# If row_9_current = (row_0_healthy + row_5_healthy + row_6_healthy + row_9_healthy)/4,
# and mis rows (0,5,6) are close to healthy, then healthy row_9 = 4*row_9_current - (row_0+row_5+row_6).
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

group1_mis = [0,5,6]
group1_target = 9
group2_mis = [4,8,11]
group2_target = 3

# Recovery for group 1
r9 = fc2_w[group1_target]
sum_mis1 = np.sum(fc2_w[group1_mis], axis=0)
r9_healthy_est = 4 * r9 - sum_mis1
print("Estimated healthy row 9 norm:", np.linalg.norm(r9_healthy_est))
print("Original row 9 norm:", np.linalg.norm(r9))

# Recovery for group 2
r3 = fc2_w[group2_target]
sum_mis2 = np.sum(fc2_w[group2_mis], axis=0)
r3_healthy_est = 4 * r3 - sum_mis2
print("\nEstimated healthy row 3 norm:", np.linalg.norm(r3_healthy_est))
print("Original row 3 norm:", np.linalg.norm(r3))

# Check cosine sim of estimated healthy with the mis rows (should be low if healthy)
print("\nCosine sim of estimated r9_healthy with mis rows:")
for i in group1_mis:
    cos = np.dot(r9_healthy_est, fc2_w[i]) / (np.linalg.norm(r9_healthy_est)*np.linalg.norm(fc2_w[i])+1e-10)
    print(f"  row {i}: {cos:.4f}")
print("Cosine sim of estimated r3_healthy with mis rows:")
for i in group2_mis:
    cos = np.dot(r3_healthy_est, fc2_w[i]) / (np.linalg.norm(r3_healthy_est)*np.linalg.norm(fc2_w[i])+1e-10)
    print(f"  row {i}: {cos:.4f}")

# Also check if the mis rows themselves might be corrupted (should we adjust them?)
# We could also try to adjust mis rows by subtracting the target direction that was added.
# If row_0_current = row_0_healthy + alpha * row_9_healthy (because pushed towards target),
# then we can't easily separate. But maybe the mis rows are mostly healthy and just need to be orthogonalized slightly.
# Let's also check dot products between mis rows and target rows currently:
print("\nCurrent dot products:")
for t, mis in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    wt = fc2_w[t]
    for i in mis:
        wi = fc2_w[i]
        print(f"  {t}·{i}: {np.dot(wt, wi):.4f}")
