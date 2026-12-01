# WHY: Use moment matching to recover healthy rows from corrupted ones
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]
group2 = [3, 4, 8, 11]

# Compute statistics of unaffected rows
U = fc2_w[unaff_idx]  # 4x128
# Mean of unaffected rows
mu_u = np.mean(U, axis=0)
# Center
U_centered = U - mu_u
# Covariance
cov_u = U_centered @ U_centered.T / 4  # 4x4
# We'll use the average norm and average dot product
norms_u = np.linalg.norm(U, axis=1)
avg_norm_u = np.mean(norms_u)
print("Unaffected avg norm:", avg_norm_u)

# Pairwise dot products
dots_u = []
for i in range(4):
    for j in range(i+1, 4):
        dots_u.append(np.dot(U[i], U[j]))
avg_dot_u = np.mean(dots_u)
print("Unaffected avg pairwise dot:", avg_dot_u)

# For group 1, we want to find parameters a (scaling for mis rows) and b (subtraction from target) such that the new rows have similar norm and dot products.
# Let c0, c5, c6, c9 be corrupted rows.
# Propose: r0 = s * c0, r5 = s * c5, r6 = s * c6, r9 = c9 - t * (c0 + c5 + c6)
# Choose s, t to match avg norm and avg dot.
c0, c5, c6, c9 = fc2_w[group1]

# Compute average norm of reconstructed rows as function of s, t
def stats1(s, t):
    r0 = s * c0
    r5 = s * c5
    r6 = s * c6
    r9 = c9 - t * (c0 + c5 + c6)
    rows = [r0, r5, r6, r9]
    norms = [np.linalg.norm(r) for r in rows]
    dots = []
    for i in range(4):
        for j in range(i+1, 4):
            dots.append(np.dot(rows[i], rows[j]))
    return np.mean(norms), np.mean(dots)

# Grid search over s, t
best_s, best_t = 1.0, 0.0
best_err = float('inf')
for s in np.linspace(0.5, 2.0, 31):
    for t in np.linspace(-0.5, 1.5, 41):
        avg_n, avg_d = stats1(s, t)
        err = (avg_n - avg_norm_u)**2 + (avg_d - avg_dot_u)**2
        if err < best_err:
            best_err = err
            best_s, best_t = s, t
print(f"Best s={best_s:.3f}, t={best_t:.3f}, err={best_err:.6f}")
avg_n, avg_d = stats1(best_s, best_t)
print(f"Resulting avg norm={avg_n:.4f}, avg dot={avg_d:.4f}")

# Similarly for group2
c3, c4, c8, c11 = fc2_w[group2]
def stats2(s, t):
    r3 = c3 - t * (c4 + c8 + c11)
    r4 = s * c4
    r8 = s * c8
    r11 = s * c11
    rows = [r3, r4, r8, r11]
    norms = [np.linalg.norm(r) for r in rows]
    dots = []
    for i in range(4):
        for j in range(i+1, 4):
            dots.append(np.dot(rows[i], rows[j]))
    return np.mean(norms), np.mean(dots)

best_s2, best_t2 = 1.0, 0.0
best_err2 = float('inf')
for s in np.linspace(0.5, 2.0, 31):
    for t in np.linspace(-0.5, 1.5, 41):
        avg_n, avg_d = stats2(s, t)
        err = (avg_n - avg_norm_u)**2 + (avg_d - avg_dot_u)**2
        if err < best_err2:
            best_err2 = err
            best_s2, best_t2 = s, t
print(f"Best s2={best_s2:.3f}, t2={best_t2:.3f}, err={best_err2:.6f}")
avg_n2, avg_d2 = stats2(best_s2, best_t2)
print(f"Resulting avg norm={avg_n2:.4f}, avg dot={avg_d2:.4f}")
