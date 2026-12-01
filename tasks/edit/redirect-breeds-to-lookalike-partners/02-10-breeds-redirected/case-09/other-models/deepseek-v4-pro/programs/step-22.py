# WHY: Solve a single LP for alpha and gamma (total bias) for all target classes to maximize minimum margin over prototypes.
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
n_targets = len(targets)

# Prototypes: original w_i
protos = fc2_w  # (20, 128)

# Precompute dot products between all original weight vectors
D = protos @ protos.T  # (20,20)

# For each target t, we need the source s(t)
s_of_t = target_to_src

# Variables: for each target t: alpha_t (index 0..9), gamma_t (index 10..19), and m (index 20)
n_vars = 2 * n_targets + 1
var_alpha = {t: i for i, t in enumerate(targets)}
var_gamma = {t: i + n_targets for i, t in enumerate(targets)}
m_idx = 2 * n_targets

# Bounds
bounds = []
for t in targets:
    bounds.append((0.5, 2.0))  # alpha
for t in targets:
    base_b = fc2_b[t] + fc2_b[s_of_t[t]]
    bounds.append((base_b - 1.0, base_b + 1.0))  # gamma
bounds.append((None, None))  # m

# Constraints
A_rows = []
b_rows = []

for i in range(n_classes):
    d = src_target.get(i, i)  # desired target for prototype i
    # For each j in targets, j != d
    for j in targets:
        if j == d:
            continue
        # logit_d - logit_j >= m
        # => (alpha_d * D[s(d), i] + gamma_d + D[d, i]) - (alpha_j * D[s(j), i] + gamma_j + D[j, i]) >= m
        # => alpha_d * D[s(d), i] - alpha_j * D[s(j), i] + gamma_d - gamma_j + (D[d,i] - D[j,i]) - m >= 0
        # Standard form: A_ub @ x <= b_ub. We have - (expr) <= - (D[d,i] - D[j,i])? Actually:
        # expr >= m  =>  -expr + m <= - (D[d,i] - D[j,i])? Let's rearrange carefully.
        # We want: alpha_d * a_d + gamma_d - alpha_j * a_j - gamma_j + base_diff >= m
        # where a_d = D[s(d), i], a_j = D[s(j), i], base_diff = D[d,i] - D[j,i].
        # => alpha_d * a_d - alpha_j * a_j + gamma_d - gamma_j - m >= -base_diff
        # Multiply by -1: -alpha_d*a_d + alpha_j*a_j - gamma_d + gamma_j + m <= base_diff
        # So row: m coeff 1, alpha_d coeff -a_d, alpha_j coeff +a_j, gamma_d coeff -1, gamma_j coeff +1.
        row = np.zeros(n_vars)
        row[m_idx] = 1.0
        row[var_alpha[d]] = -D[s_of_t[d], i]
        row[var_alpha[j]] = D[s_of_t[j], i]
        row[var_gamma[d]] = -1.0
        row[var_gamma[j]] = 1.0
        A_rows.append(row)
        b_rows.append(D[d, i] - D[j, i])

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

print("Number of constraints:", len(A_rows))
print("A_ub shape:", A_ub.shape)

# Objective: maximize m => minimize -m
c = np.zeros(n_vars)
c[m_idx] = -1.0

# Solve LP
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
    print("Base biases (additive):", {t: fc2_b[t] + fc2_b[s_of_t[t]] for t in targets})
    
    # Build new weights and biases
    new_w = np.zeros_like(fc2_w)
    new_b = np.zeros_like(fc2_b)
    for s in src_target.keys():
        new_w[s] = 0.0
        new_b[s] = -M
    for t in targets:
        s = s_of_t[t]
        new_w[t] = fc2_w[t] + alphas[t] * fc2_w[s]
        new_b[t] = gammas[t]
    
    # Evaluate margins on prototypes
    E_new = protos @ new_w.T + new_b[None, :]
    print("\nFinal prototype margins:")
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
    
    # Save candidate
    np.savez('/work/answer_full_lp.npz', new_fc2_w=new_w, new_fc2_b=new_b)
    print("Saved answer_full_lp.npz")
else:
    print("LP failed")
