# WHY: Compute full E_new matrix under additive scheme, find bottlenecks, and set up LP to optimize biases for target classes.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

n_classes = 20
dim = 128

# Build additive weights
new_w = fc2_w.copy()
new_b = fc2_b.copy()
M = 1e6
src_target = {s: t for s, t in redirect}
for s, t in redirect:
    new_w[t] += fc2_w[s]
    new_b[t] += fc2_b[s]
    new_w[s] = 0.0
    new_b[s] = -M

# Compute prototype logits
prototypes = fc2_w  # use original weights as prototypes
E = prototypes @ new_w.T + new_b[None, :]  # (20,20)

print("E matrix under additive:")
# Find minimum margin for each prototype
min_margins = []
for i in range(n_classes):
    d = src_target.get(i, i)
    row = E[i]
    desired_logit = row[d]
    others = np.delete(row, d)
    max_other = np.max(others)
    margin = desired_logit - max_other
    min_margins.append(margin)
    other_class = np.argmax(others)
    if other_class >= d: other_class += 1
    print(f" i={i:2d}: desired={d:2d}, logit={desired_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")

print(f"\nOverall minimum margin: {np.min(min_margins):.4f} at class {np.argmin(min_margins)}")

# Now set up LP to adjust biases for target classes only.
# Variables: for each target t, delta_b[t] (bias adjustment), and margin variable m.
targets = sorted(set(src_target.values()))
n_targets = len(targets)
var_idx = {}
for idx, t in enumerate(targets):
    var_idx[t] = idx
m_idx = n_targets
n_vars = n_targets + 1

# Current biases for targets (from additive)
b_add = new_b.copy()

# Constraints: for each prototype i, desired d_i, for each j in targets, j != d_i:
# logit_d_i - logit_j >= m
# logit_j = w'_j·w_i + b'_j = w'_j·w_i + (b_add[j] + delta_b[j])
# logit_d_i = w'_d_i·w_i + (b_add[d_i] + delta_b[d_i])
# So: (w'_d_i·w_i + b_add[d_i] + delta_b[d_i]) - (w'_j·w_i + b_add[j] + delta_b[j]) >= m
# => delta_b[d_i] - delta_b[j] + (base_diff) >= m, where base_diff = (w'_d_i·w_i + b_add[d_i]) - (w'_j·w_i + b_add[j])
# base_diff is the current margin between d_i and j.
# We want m as large as possible, but we also need to bound delta_b to prevent extreme biases.
# Bounds: delta_b in [-0.5, 0.5] (reasonable range)
# Objective: maximize m

A_rows = []
b_rows = []
base_diffs = []

for i in range(n_classes):
    d = src_target.get(i, i)
    # Only need to consider j in targets, j != d
    # But d might be a target always (since source desired is target)
    # If d is a source? No, d is target because source prototypes have desired = target.
    # So d is always a target.
    for j in targets:
        if j == d:
            continue
        # base_diff = E[i,d] - E[i,j]
        base_diff = E[i, d] - E[i, j]
        # Constraint: delta_b[d] - delta_b[j] + base_diff >= m
        # => m - delta_b[d] + delta_b[j] <= base_diff
        row = np.zeros(n_vars)
        row[m_idx] = 1.0
        row[var_idx[d]] = -1.0
        row[var_idx[j]] = 1.0
        A_rows.append(row)
        b_rows.append(base_diff)

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

# Bounds
bounds = []
for t in targets:
    bounds.append((-0.5, 0.5))
bounds.append((None, None))  # m unbounded? We'll bound m below? We want maximize, but linprog minimizes c^T x. So we set c = [0,...,0, -1] and let m free. But to avoid unbounded, we can set m in [-10, 10] or just let it be. linprog might handle unbounded.
# Actually, for maximization, we can just not bound m. linprog with method='highs' handles unbounded.
# But we might need to set m lower bound? Not necessary.

c = np.zeros(n_vars)
c[m_idx] = -1.0  # minimize -m => maximize m

# Solve LP
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

print("\nLP result:")
print("Success:", res.success)
print("Status:", res.status)
print("Message:", res.message)
if res.success:
    m_opt = res.x[m_idx]
    print("Optimal margin m:", m_opt)
    delta_b = {t: res.x[var_idx[t]] for t in targets}
    print("Delta biases:", delta_b)
    
    # Build new biases
    new_b_opt = b_add.copy()
    for t, db in delta_b.items():
        new_b_opt[t] += db
    
    # Recompute margins
    E_opt = prototypes @ new_w.T + new_b_opt[None, :]
    print("\nMargins after bias optimization:")
    min_margins_opt = []
    for i in range(n_classes):
        d = src_target.get(i, i)
        row = E_opt[i]
        desired_logit = row[d]
        others = np.delete(row, d)
        max_other = np.max(others)
        margin = desired_logit - max_other
        min_margins_opt.append(margin)
        other_class = np.argmax(others)
        if other_class >= d: other_class += 1
        print(f" i={i:2d}: desired={d:2d}, logit={desired_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")
    print(f"\nNew minimum margin: {np.min(min_margins_opt):.4f} at class {np.argmin(min_margins_opt)}")
    
    # Save candidate
    np.savez('/work/answer_bias_opt.npz', new_fc2_w=new_w, new_fc2_b=new_b_opt)
    print("Saved answer_bias_opt.npz")
else:
    print("LP failed")
