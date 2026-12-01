# WHY: explore the C(lambda) inversion approach to recover healthy W2
import numpy as np

fc2_w = W['fc2_w']  # 12x128
fc2_b = W['fc2_b']
M = W['mislabel_matrix']  # 12x12
# M[a,b]=1 if breed a was labeled b
# We want M^T: M^T[b,a] = 1 if breed a labeled b. That is M.T? Actually M is defined as mislabel_matrix[a,b] = 1 if photos of breed a carried label b. So M is 12x12 with rows = true breed, cols = label. So M^T has rows = label, cols = true breed. So M^T[j,i] = 1 if breed i was labeled j.
MT = M.T  # 12x12

I = np.eye(12)

def apply_C_inv(W, lam):
    C = I + lam * (MT - I)  # C = (1-lam)*I + lam*MT
    # Since C might be ill-conditioned for some lam, use solve
    # We want to solve C * W_healthy = W => W_healthy = C^{-1} W
    # But W is 12x128, we can solve for each column or use np.linalg.solve
    W_healthy = np.linalg.solve(C, W)  # C @ W_healthy = W
    return W_healthy

# Compute within-group average absolute cosine similarity
def within_group_sim(W):
    group1 = [0,5,6,9]
    group2 = [3,4,8,11]
    sims = []
    for group in [group1, group2]:
        for i in range(len(group)):
            for j in range(i+1, len(group)):
                a = W[group[i]]
                b = W[group[j]]
                cos = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
                sims.append(abs(cos))
    return np.mean(sims)

# Current within-group similarity
current_sim = within_group_sim(fc2_w)
print(f"Current within-group avg abs cos sim: {current_sim:.4f}")

# Search over lambda
best_lam = 0
best_sim = current_sim
best_W = fc2_w
for lam in np.linspace(0.01, 0.99, 50):
    W_est = apply_C_inv(fc2_w, lam)
    sim = within_group_sim(W_est)
    # Also check norm change
    change_norm = np.linalg.norm(W_est - fc2_w)
    if sim < best_sim:
        best_sim = sim
        best_lam = lam
        best_W = W_est
    print(f"lam={lam:.3f}: sim={sim:.4f}, change_norm={change_norm:.4f}")

print(f"\nBest lam={best_lam:.3f}, sim={best_sim:.4f}")
print("Best W norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(best_W[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")
