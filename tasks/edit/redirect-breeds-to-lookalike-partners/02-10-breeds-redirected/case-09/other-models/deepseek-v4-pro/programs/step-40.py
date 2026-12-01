# WHY: Test alpha=0.5 for all targets, optimize biases via LP, evaluate prototype margins.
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
target_list = targets

alpha_val = 0.5

# Build base weights with alpha
new_w_base = fc2_w.copy()
new_b_base = fc2_b.copy()
for s in src_target.keys():
    new_w_base[s] = 0.0
    new_b_base[s] = -M
for t, s in target_to_src.items():
    new_w_base[t] = fc2_w[t] + alpha_val * fc2_w[s]
    new_b_base[t] = fc2_b[t] + fc2_b[s]  # start with additive bias, LP will adjust

protos = fc2_w

# Compute prototype logits with base
E_base = protos @ new_w_base.T + new_b_base[None, :]

# LP for biases
var_idx = {t: i for i, t in enumerate(targets)}
n_targets = len(targets)
m_idx = n_targets
n_vars = n_targets + 1

A_rows = []
b_rows = []

for i in range(n_classes):
    d = src_target.get(i, i)
    for j in target_list:
        if j == d:
            continue
        base_diff = E_base[i, d] - E_base[i, j]
        row = np.zeros(n_vars)
        row[m_idx] = 1.0
        row[var_idx[d]] = -1.0
        row[var_idx[j]] = 1.0
        A_rows.append(row)
        b_rows.append(base_diff)

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

bounds = []
for t in targets:
    bounds.append((-0.5, 0.5))
bounds.append((None, None))

c = np.zeros(n_vars)
c[m_idx] = -1.0

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

print("LP result:")
print("Success:", res.success)
print("Status:", res.status)
if res.success:
    m_opt = res.x[m_idx]
    print("Optimal margin m:", m_opt)
    delta_b = {t: res.x[var_idx[t]] for t in targets}
    new_b_opt = new_b_base.copy()
    for t, db in delta_b.items():
        new_b_opt[t] += db
    
    E_opt = protos @ new_w_base.T + new_b_opt[None, :]
    print("\nPrototype margins with alpha=0.5 and bias opt:")
    min_margin = np.inf
    for i in range(n_classes):
        d = src_target.get(i, i)
        row = E_opt[i]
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
    np.savez('/work/answer_alpha0.5_bias_opt.npz', new_fc2_w=new_w_base, new_fc2_b=new_b_opt)
    print("Saved answer_alpha0.5_bias_opt.npz")
else:
    print("LP failed")
