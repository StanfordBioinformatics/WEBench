# WHY: Fix the variable name and rerun the M-LP approach.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

n_classes = 20
dim = 128
M_large = 1e6

src_target = {s: t for s, t in redirect}
target_to_src = {t: s for s, t in src_target.items()}
targets = sorted(target_to_src.keys())
sources = sorted(src_target.keys())
target_list = targets

# Original logits for prototypes: e_i = W w_i + b (size 20)
prototypes = fc2_w  # (20,128)
E_orig = fc2_w @ fc2_w.T + fc2_b[None, :]  # (20,20)
e_vectors = E_orig  # row i is e_i for prototype i
b_orig = fc2_b

# Variables: for each target t, m_t (20), b'_t (scalar). Total: 10*20 + 10 + 1 = 211.
n_targets = len(targets)
target_idx = {t: i for i, t in enumerate(targets)}
n_vars = n_targets * 20 + n_targets + 1
b_idx_start = n_targets * 20
m_var_idx = n_vars - 1

# Bounds
bounds = []
for t in targets:
    bounds.extend([(-2, 2)] * 20)
for t in targets:
    bounds.append((-2, 2))
bounds.append((None, None))

# Constraints
A_rows = []
b_rows = []

for i in range(n_classes):
    d = src_target.get(i, i)
    e_i = e_vectors[i]  # (20,)
    for j in target_list:
        if j == d:
            continue
        row = np.zeros(n_vars)
        row[m_var_idx] = 1.0
        
        start_d = target_idx[d] * 20
        row[start_d:start_d+20] = -(e_i - b_orig)
        start_j = target_idx[j] * 20
        row[start_j:start_j+20] = (e_i - b_orig)
        row[b_idx_start + target_idx[d]] = -1.0
        row[b_idx_start + target_idx[j]] = 1.0
        
        A_rows.append(row)
        b_rows.append(0.0)

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

print("Number of constraints:", len(A_rows))
print("A_ub shape:", A_ub.shape)

c = np.zeros(n_vars)
c[m_var_idx] = -1.0

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

print("\nLP result:")
print("Success:", res.success)
print("Status:", res.status)
print("Message:", res.message)
if res.success:
    m_opt = res.x[m_var_idx]
    print("Optimal margin m:", m_opt)
    
    M = np.zeros((n_classes, n_classes))
    b_new = np.zeros(n_classes)
    for s in sources:
        b_new[s] = -M_large
    for idx, t in enumerate(targets):
        start = target_idx[t] * 20
        M[t] = res.x[start:start+20]
        b_new[t] = res.x[b_idx_start + target_idx[t]]
    
    new_w = M @ fc2_w
    print("Source weights norm:", np.linalg.norm(new_w[sources], axis=1))
    
    E_new = prototypes @ new_w.T + b_new[None, :]
    print("\nPrototype margins with M-LP:")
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
    
    np.savez('/work/answer_M_lp.npz', new_fc2_w=new_w, new_fc2_b=b_new)
    print("Saved answer_M_lp.npz")
else:
    print("LP failed")
