# WHY: Maximize the minimum z-score (margin / std) on the proxy means by adjusting biases only (weights fixed to average).
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

sigma2 = 0.039966
mu = sigma2 * fc2_w

source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = sorted(source_to_target.values())
active_to_idx = {c: i for i, c in enumerate(targets)}
n_active = len(targets)

# Average weights
new_w = np.zeros_like(fc2_w)
for t in targets:
    s = target_to_source[t]
    new_w[t] = (fc2_w[t] + fc2_w[s]) / 2.0
for s in sources:
    new_w[s] = 0.0

# Build LP to maximize minimum z-score
# Variables: b (10) and m (1). Fix b_0 = 0.
A_ub = []
b_ub = []
A_eq = [[1.0] + [0.0]*(n_active-1) + [0.0]]
b_eq = [0.0]

for j in range(20):
    y = source_to_target.get(j, j)
    idx_y = active_to_idx[y]
    for k in targets:
        if k == y:
            continue
        idx_k = active_to_idx[k]
        diff_w = new_w[y] - new_w[k]
        mean_diff = np.dot(diff_w, mu[j])
        std_diff = np.sqrt(sigma2 * np.sum(diff_w**2))
        # constraint: b_y - b_k - m * std_diff >= -mean_diff
        # => -b_y + b_k + m * std_diff <= mean_diff
        row = [0.0] * (n_active + 1)
        row[idx_y] = -1.0
        row[idx_k] = 1.0
        row[n_active] = std_diff  # coefficient for m
        A_ub.append(row)
        b_ub.append(mean_diff)

A_ub = np.array(A_ub)
b_ub = np.array(b_ub)
A_eq = np.array(A_eq)
b_eq = np.array(b_eq)

bounds = [(-10, 10)] * n_active + [(0, 10)]
c = [0.0] * n_active + [-1.0]  # maximize m

res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP status:", res.success, res.message)
if res.success:
    b_rel = res.x[:n_active]
    m_opt = res.x[n_active]
    print(f"Optimal minimum z-score: {m_opt:.6f}")
    print("Relative biases:", b_rel)
else:
    print("LP failed")
    b_rel = np.zeros(n_active)
    m_opt = 0.0

# Set absolute biases using LDA baseline for class 0
norms_sq = np.sum(fc2_w**2, axis=1)
A_reg = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A_reg, fc2_b, rcond=None)
K_orig = coeff[1]
b0_lda = -0.5 * sigma2 * np.sum(new_w[0]**2) + K_orig + np.log(2)

new_b = np.zeros(20)
for i, t in enumerate(targets):
    new_b[t] = b0_lda + (b_rel[i] - b_rel[0])
for s in sources:
    new_b[s] = -1000.0

# Evaluate z-scores
print("\nDetailed z-scores:")
min_z = np.inf
for j in range(20):
    y = source_to_target.get(j, j)
    w_y = new_w[y]
    b_y = new_b[y]
    for k in range(20):
        if k == y or new_b[k] < -999:
            continue
        w_k = new_w[k]
        b_k = new_b[k]
        diff_w = w_y - w_k
        diff_b = b_y - b_k
        mean_diff = np.dot(diff_w, mu[j]) + diff_b
        std_diff = np.sqrt(sigma2 * np.sum(diff_w**2))
        z = mean_diff / std_diff if std_diff > 0 else (np.inf if mean_diff > 0 else -np.inf)
        if z < min_z:
            min_z = z
            worst = (j, y, k, mean_diff, std_diff, z)
print(f"Worst z: {min_z:.6f} (class {worst[0]}, req {worst[1]}, vs {worst[2]}, margin={worst[3]:.6f}, std={worst[4]:.6f})")

# Also check that all proxy means are correctly classified
print("\nProxy means classification:")
all_ok = True
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    ok = pred == required
    if not ok:
        all_ok = False
        print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} FAIL")
if all_ok:
    print("  All correct.")

# Save candidate
np.savez('/work/candidate_zopt.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate_zopt.npz")
