# WHY: Solve LP with variables alpha, gamma for each target and margin m, adding constraints that self-logit of each target >= original self-logit - 0.3.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

n_classes = 20
dim = 128
M = 1e6

src_target = {s: t for s, t in redirect}
target_to_src = {t: s for s, t in src_target.items()}
targets = sorted(target_to_src.keys())
sources = sorted(src_target.keys())
n_targets = len(targets)

protos = fc2_w  # (20, 128)
D = protos @ protos.T  # (20,20)

# Variables: alpha_t (0..n_targets-1), gamma_t (n_targets..2*n_targets-1), m (2*n_targets)
n_vars = 2 * n_targets + 1
var_alpha = {t: i for i, t in enumerate(targets)}
var_gamma = {t: i + n_targets for i, t in enumerate(targets)}
m_idx = 2 * n_targets

# Bounds
bounds = []
for t in targets:
    bounds.append((0.5, 2.0))  # alpha
for t in targets:
    s = target_to_src[t]
    base = fc2_b[t] + fc2_b[s]
    bounds.append((base - 1.0, base + 1.0))  # gamma
bounds.append((None, None))  # m

# Constraints
A_rows = []
b_rows = []

# Margin constraints: for each prototype i (0..19), desired d = src_target.get(i,i), for all j in targets, j != d:
# logit_d - logit_j >= m
# logit_d = (w_d + alpha_d w_{s(d)})·w_i + gamma_d = D[d,i] + alpha_d * D[s(d), i] + gamma_d
# logit_j = D[j,i] + alpha_j * D[s(j), i] + gamma_j
# => D[d,i] + alpha_d * D[s(d),i] + gamma_d - D[j,i] - alpha_j * D[s(j),i] - gamma_j - m >= 0
# Rearranged for A_ub x <= b_ub: 
# -alpha_d*D[s(d),i] + alpha_j*D[s(j),i] - gamma_d + gamma_j + m <= D[d,i] - D[j,i]
for i in range(n_classes):
    d = src_target.get(i, i)  # desired target for prototype i
    for j in target_list:
        if j == d:
            continue
        row = np.zeros(n_vars)
        row[m_idx] = 1.0
        row[var_alpha[d]] = -D[target_to_src[d], i]
        row[var_alpha[j]] = D[target_to_src[j], i]
        row[var_gamma[d]] = -1.0
        row[var_gamma[j]] = 1.0
        A_rows.append(row)
        b_rows.append(D[d, i] - D[j, i])

# Self-logit constraints: for each target t, logit_t on prototype t >= L_t
# logit_t(t) = D[t,t] + alpha_t * D[s(t), t] + gamma_t >= L_t
# => -alpha_t * D[s(t), t] - gamma_t <= D[t,t] - L_t
# We'll set L_t = original self-logit - 0.3 (but at least 0.5 to ensure positive)
orig_self = np.diag(D) + fc2_b  # original self-logits
for t in targets:
    L_t = max(orig_self[t] - 0.3, 0.5)  # lower bound for self-logit
    s = target_to_src[t]
    row = np.zeros(n_vars)
    row[var_alpha[t]] = -D[s, t]
    row[var_gamma[t]] = -1.0
    A_rows.append(row)
    b_rows.append(D[t, t] - L_t)

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

print("Number of constraints:", len(A_rows))
print("A_ub shape:", A_ub.shape)

c = np.zeros(n_vars)
c[m_idx] = -1.0  # maximize m

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

print("\nLP result:")
print("Success:", res.success)
print("Status:", res.status)
print("Message:", res.message)
if res.success:
    m_opt = res.x[m_idx]
    print("Optimal margin m:", m_opt)
    alphas = {t: res.x[var_alpha[t]] for t in targets}
    gammas = {t: res.x[var_gamma[t]] for t in targets}
    print("Alphas:", alphas)
    print("Gammas:", gammas)
    print("Original self-logits:", {t: orig_self[t] for t in targets})
    
    # Build new weights and biases
    new_w = np.zeros_like(fc2_w)
    new_b = np.zeros_like(fc2_b)
    for s in sources:
        new_w[s] = 0.0
        new_b[s] = -M
    for t in targets:
        s = target_to_src[t]
        new_w[t] = fc2_w[t] + alphas[t] * fc2_w[s]
        new_b[t] = gammas[t]
    
    # Evaluate
    E_new = protos @ new_w.T + new_b[None, :]
    print("\nPrototype margins:")
    min_margin = np.inf
    for i in range(n_classes):
        d = src_target.get(i, i)
        row = E_new[i]
        desired_logit = row[d]
        others = np.delete(row, d)
        max_other = np.max(others)
        margin = desired_logit - max_other
        if margin < min_margin:
            min_margin = margin
        other_class = np.argmax(others)
        if other_class >= d: other_class += 1
        print(f" i={i:2d}: desired={d:2d}, logit={desired_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")
    print(f"Minimum margin: {min_margin:.4f}")
    
    # Self-logits
    print("\nSelf-logits:")
    for t in targets:
        logit_self = E_new[t, t]
        print(f" target {t}: self-logit={logit_self:.4f} (orig={orig_self[t]:.4f})")
    
    # Save candidate
    np.savez('/work/answer_lp_selfcon.npz', new_fc2_w=new_w, new_fc2_b=new_b)
    print("Saved answer_lp_selfcon.npz")
else:
    print("LP failed")
