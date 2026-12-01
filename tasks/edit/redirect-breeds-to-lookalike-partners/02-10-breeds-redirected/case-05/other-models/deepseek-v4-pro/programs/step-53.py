# WHY: Build final candidate with average weights and LP-adjusted biases to maximize margin on proxy means.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

# Estimate sigma2 and K from original (using isotropic assumption)
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
sigma2 = coeff[0]
K_orig = coeff[1]  # = log(1/20) + C
log_prior_orig = np.log(1/20)
C_orig = K_orig - log_prior_orig
print(f"sigma2 = {sigma2:.6f}, K_orig = {K_orig:.6f}, C_orig = {C_orig:.6f}")

# Build mappings
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())
active_list = sorted(targets)  # [0,1,3,6,8,11,13,14,18,19]

# Compute average weights
new_w = np.zeros_like(fc2_w)
for t in targets:
    s = target_to_source[t]
    new_w[t] = (fc2_w[t] + fc2_w[s]) / 2.0
for s in sources:
    new_w[s] = 0.0

# Now set up LP to find biases that maximize margin on proxy means
# Proxy means: mu = sigma2 * fc2_w  (assuming mu0=0, which is consistent with the isotropic LDA representation)
mu = sigma2 * fc2_w  # (20,128)

# We'll use the LP biases relative to class 0.
# Let active_to_idx map target to index 0..9
active_to_idx = {c: i for i, c in enumerate(active_list)}
n_active = len(active_list)

# Variables: b (10) and margin m. We'll fix b_0 = 0.
# Constraints: for each j (0..19), for each k in targets with k != required target y[j]:
# (w_y^T mu_j + b_y) - (w_k^T mu_j + b_k) >= m
# => b_y - b_k - m >= - (w_y - w_k)^T mu_j

# Build constraints
A_ub = []
b_ub = []
# b_0 = 0 equality
A_eq = [[1.0] + [0.0]*9 + [0.0]]  # b_0 = 0
b_eq = [0.0]

for j in range(20):
    y = source_to_target.get(j, j)  # required target
    idx_y = active_to_idx[y]
    for k in targets:
        if k == y:
            continue
        idx_k = active_to_idx[k]
        const = np.dot(new_w[y] - new_w[k], mu[j])
        # inequality: b_y - b_k - m >= -const
        # -> -b_y + b_k + m <= const
        row = [0.0] * (n_active + 1)
        row[idx_y] = -1.0
        row[idx_k] = 1.0
        row[n_active] = 1.0  # m
        A_ub.append(row)
        b_ub.append(const)

A_ub = np.array(A_ub)
b_ub = np.array(b_ub)
A_eq = np.array(A_eq)
b_eq = np.array(b_eq)

# Bounds
bounds = [(-10, 10)] * n_active + [(0, 10)]

c = [0.0]*n_active + [-1.0]  # maximize m

from scipy.optimize import linprog
res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
if res.success:
    b_rel = res.x[:n_active]
    margin = res.x[n_active]
    print(f"LP optimal margin: {margin:.6f}")
    print("Relative biases:", b_rel)
else:
    print("LP failed")
    # fallback: use zeros
    b_rel = np.zeros(n_active)

# Now compute absolute biases: we need to shift so that the biases are in a reasonable range.
# Use LDA formula for class 0 to get absolute scale.
# For class 0 (target 0, source 4):
w0 = new_w[0]
b0_lda = -0.5 * sigma2 * np.sum(w0**2) + K_orig + np.log(2)  # because K_orig includes log(1/20), and we add log(2) for new prior log(2/20) = log(1/20) + log(2)
print(f"b0_lda = {b0_lda:.4f}")

# Set biases for all active classes
new_b = np.zeros(20)
for i, t in enumerate(active_list):
    # b_t = b0_lda + (b_rel[i] - b_rel[0])  because b_rel[0]=0
    new_b[t] = b0_lda + (b_rel[i] - b_rel[0])

for s in sources:
    new_b[s] = -1000.0

# Evaluate on proxy means
print("\nEvaluation on proxy means:")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

print("\nMargins:")
min_margin = np.inf
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    required = source_to_target.get(j, j)
    ok = top1 == required
    if margin < min_margin:
        min_margin = margin
    print(f"  Class {j:2d}: pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
print(f"Minimum margin: {min_margin:.6f}")

# Save candidate
np.savez('/work/candidate_final.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate_final.npz")
