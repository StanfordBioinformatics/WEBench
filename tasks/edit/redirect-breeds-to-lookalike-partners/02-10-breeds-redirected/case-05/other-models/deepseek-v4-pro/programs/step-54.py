# WHY: Solve LP with original target weights (not averaged) to maximize margin on proxy means.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

sigma2 = 0.039966  # from regression
mu = sigma2 * fc2_w  # proxy means

source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = sorted(source_to_target.values())  # [0,1,3,6,8,11,13,14,18,19]
active_to_idx = {c: i for i, c in enumerate(targets)}
n_active = len(targets)

# Weights: keep original for targets, zero for sources
new_w = np.zeros_like(fc2_w)
for t in targets:
    new_w[t] = fc2_w[t]  # original target weight
for s in sources:
    new_w[s] = 0.0

# Build LP
A_ub = []
b_ub = []
# Fix b for first target (class 0) = 0
A_eq = [[1.0] + [0.0]*(n_active-1) + [0.0]]
b_eq = [0.0]

for j in range(20):
    y = source_to_target.get(j, j)  # required target
    idx_y = active_to_idx[y]
    for k in targets:
        if k == y:
            continue
        idx_k = active_to_idx[k]
        const = np.dot(new_w[y] - new_w[k], mu[j])
        # b_y - b_k - m >= -const => -b_y + b_k + m <= const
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

bounds = [(-10, 10)] * n_active + [(0, 10)]
c = [0.0] * n_active + [-1.0]  # maximize m

res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP status:", res.success, res.message)
if res.success:
    b_rel = res.x[:n_active]
    margin = res.x[n_active]
    print(f"Optimal margin: {margin:.6f}")
    print("Relative biases:", b_rel)
else:
    print("LP failed")
    b_rel = np.zeros(n_active)
    margin = 0.0

# Set absolute biases
log_prior_orig = np.log(1/20)
norms_sq = np.sum(fc2_w**2, axis=1)
A_reg = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A_reg, fc2_b, rcond=None)
K_orig = coeff[1]
b0_lda = -0.5 * sigma2 * np.sum(fc2_w[0]**2) + K_orig  # original bias for class 0 under isotropic model

new_b = np.zeros(20)
for i, t in enumerate(targets):
    new_b[t] = b0_lda + (b_rel[i] - b_rel[0])
for s in sources:
    new_b[s] = -1000.0

# Evaluate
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
    sorted_idx = np.argsort(logits)[[::-1]]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    required = source_to_target.get(j, j)
    ok = top1 == required
    if margin < min_margin:
        min_margin = margin
    print(f"  Class {j:2d}: pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
print(f"Minimum margin: {min_margin:.6f}")

# Save
np.savez('/work/candidate_keep_lp.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate_keep_lp.npz")
