# WHY: Build final candidate with optimized mixture coefficients and corresponding LP biases, and evaluate on proxy means.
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

# Optimized alphas from previous COBYLA run (rounded)
optimal_alphas = [0.53456553, 0.43769366, 0.9729108, 0.38033949, 0.46970084,
                  0.40998765, 0.41286237, 0.48469097, 0.41698293, 0.42244179]

# Build new weights with these alphas
new_w = np.zeros_like(fc2_w)
for i, t in enumerate(targets):
    s = target_to_source[t]
    alpha = optimal_alphas[i]
    new_w[t] = alpha * fc2_w[t] + (1 - alpha) * fc2_w[s]
for s in sources:
    new_w[s] = 0.0

# Solve LP for biases with these new weights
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
        const = sigma2 * np.dot(new_w[y] - new_w[k], fc2_w[j])
        row = [0.0] * (n_active + 1)
        row[idx_y] = -1.0
        row[idx_k] = 1.0
        row[n_active] = 1.0
        A_ub.append(row)
        b_ub.append(const)

A_ub = np.array(A_ub)
b_ub = np.array(b_ub)
A_eq = np.array(A_eq)
b_eq = np.array(b_eq)

bounds = [(-10, 10)] * n_active + [(0, 10)]
c = [0.0] * n_active + [-1.0]

res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
if res.success:
    b_rel = res.x[:n_active]
    margin = res.x[n_active]
    print(f"LP optimal margin: {margin:.6f}")
    print("Relative biases:", b_rel)
else:
    print("LP failed")
    b_rel = np.zeros(n_active)
    margin = 0.0

# Set absolute biases using LDA baseline for class 0
norms_sq = np.sum(fc2_w**2, axis=1)
A_reg = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A_reg, fc2_b, rcond=None)
K_orig = coeff[1]
# For new class 0, its weight is new_w[0]. Its bias under LDA with prior log(2/20) would be:
b0_lda = -0.5 * sigma2 * np.sum(new_w[0]**2) + K_orig + np.log(2)
# But we have relative biases; we set b_0 = b0_lda and add relative differences.
new_b = np.zeros(20)
for i, t in enumerate(targets):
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

# Save as answer
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
