# WHY: Compute optimal alpha for each group to make the target row norm match the average unaffected norm, and reconstruct healthy rows.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

unaffected_idx = [3,4,8,9]
target_norm_mean = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))
print("Mean unaffected row norm:", target_norm_mean)

# Group 1: 0 (target), 5,7,10 (affected)
g1_target = 0
g1_affected = [5,7,10]
S1 = fc2_w[g1_target] + fc2_w[g1_affected].sum(axis=0)  # 128
r_affected_sum = fc2_w[g1_affected].sum(axis=0)  # sum of faulty affected rows

# h_target = S1 - alpha * r_affected_sum
# h_affected[i] = alpha * fc2_w[g1_affected][i]
# We want norm(h_target) ≈ target_norm_mean
# Solve for alpha: ||S1 - alpha * r_affected_sum|| = target_norm_mean
# Square both sides: ||S1||^2 - 2 alpha S1·r + alpha^2 ||r||^2 = target_norm_mean^2
# Quadratic in alpha.
a_coeff = np.dot(r_affected_sum, r_affected_sum)
b_coeff = -2 * np.dot(S1, r_affected_sum)
c_coeff = np.dot(S1, S1) - target_norm_mean**2
disc = b_coeff**2 - 4*a_coeff*c_coeff
if disc >= 0:
    alpha1 = (-b_coeff + np.sqrt(disc)) / (2*a_coeff)
    alpha2 = (-b_coeff - np.sqrt(disc)) / (2*a_coeff)
    print(f"Group 1: alpha1={alpha1:.4f}, alpha2={alpha2:.4f}")
    # Choose the one that gives positive scaling? alpha should be >1 (since 1-lambda < 1, so alpha > 1)
    # Also check the resulting norms of affected rows: they become alpha * original norm.
    # We want them to be reasonable.
    for a in [alpha1, alpha2]:
        if a > 1:
            print(f"  Trying alpha={a:.4f}:")
            h_target = S1 - a * r_affected_sum
            print(f"    h_target norm: {np.linalg.norm(h_target):.4f}")
            for i in g1_affected:
                print(f"    h_{i} norm: {np.linalg.norm(a * fc2_w[i]):.4f}")
            # correlations
            print(f"    Correlations:")
            for i in [0]+g1_affected:
                for j in [0]+g1_affected:
                    if i<j:
                        if i==0:
                            vi = h_target
                        else:
                            vi = a * fc2_w[i]
                        if j==0:
                            vj = h_target
                        else:
                            vj = a * fc2_w[j]
                        cos = np.dot(vi, vj)/(np.linalg.norm(vi)*np.linalg.norm(vj)+1e-10)
                        print(f"      {i} vs {j}: {cos:.4f}")
else:
    print("Group 1: no real solution")

# Group 2: 11 (target), 1,2,6 (affected)
g2_target = 11
g2_affected = [1,2,6]
S2 = fc2_w[g2_target] + fc2_w[g2_affected].sum(axis=0)
r_affected_sum2 = fc2_w[g2_affected].sum(axis=0)

a_coeff2 = np.dot(r_affected_sum2, r_affected_sum2)
b_coeff2 = -2 * np.dot(S2, r_affected_sum2)
c_coeff2 = np.dot(S2, S2) - target_norm_mean**2
disc2 = b_coeff2**2 - 4*a_coeff2*c_coeff2
if disc2 >= 0:
    alpha1_2 = (-b_coeff2 + np.sqrt(disc2)) / (2*a_coeff2)
    alpha2_2 = (-b_coeff2 - np.sqrt(disc2)) / (2*a_coeff2)
    print(f"Group 2: alpha1={alpha1_2:.4f}, alpha2={alpha2_2:.4f}")
    for a in [alpha1_2, alpha2_2]:
        if a > 1:
            print(f"  Trying alpha={a:.4f}:")
            h_target2 = S2 - a * r_affected_sum2
            print(f"    h_target norm: {np.linalg.norm(h_target2):.4f}")
            for i in g2_affected:
                print(f"    h_{i} norm: {np.linalg.norm(a * fc2_w[i]):.4f}")
else:
    print("Group 2: no real solution")
