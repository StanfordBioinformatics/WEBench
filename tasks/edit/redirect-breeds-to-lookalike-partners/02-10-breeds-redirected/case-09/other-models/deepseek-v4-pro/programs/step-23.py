# WHY: Solve LP for M (20x20) and b' (20) such that new logits z' = M (z - b) + b' have desired max, with source rows zeroed.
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

# Original logits for prototypes: e_i = W w_i + b (size 20)
prototypes = fc2_w  # (20,128)
E_orig = fc2_w @ fc2_w.T + fc2_b[None, :]  # (20,20)  E[i,j] = w_j·w_i + b_j
e_vectors = E_orig  # row i is e_i for prototype i
b_orig = fc2_b

# Variables: for each target t, m_t (20), b'_t (scalar). Total: 10*20 + 10 = 210. Plus margin m_var = 211.
n_targets = len(targets)
target_idx = {t: i for i, t in enumerate(targets)}
n_vars = n_targets * 20 + n_targets + 1
m_idx_start = 0
b_idx_start = n_targets * 20
m_var_idx = n_vars - 1

# Bounds: m_t components in [-2, 2], b'_t in [-2, 2], m_var free
bounds = []
for t in targets:
    bounds.extend([(-2, 2)] * 20)
for t in targets:
    bounds.append((-2, 2))
bounds.append((None, None))

# Build constraints
A_rows = []
b_rows = []

for i in range(n_classes):
    d = src_target.get(i, i)  # desired target for prototype i
    e_i = e_vectors[i]  # (20,)
    for j in target_list:
        if j == d:
            continue
        # Constraint: logit_d - logit_j >= m_var
        # logit_d = m_d · (e_i - b_orig) + b'_d
        # logit_j = m_j · (e_i - b_orig) + b'_j
        # So: (m_d - m_j) · (e_i - b_orig) + (b'_d - b'_j) - m_var >= 0
        # Standard form: A_ub @ x <= b_ub. Multiply by -1:
        # - (m_d - m_j)·(e_i - b) - (b'_d - b'_j) + m_var <= 0
        # So row: m_var coeff 1, m_d coeff - (e_i - b), m_j coeff + (e_i - b), b'_d coeff -1, b'_j coeff +1.
        row = np.zeros(n_vars)
        row[m_var_idx] = 1.0
        
        # m_d part
        start_d = target_idx[d] * 20
        row[start_d:start_d+20] = -(e_i - b_orig)
        # m_j part
        start_j = target_idx[j] * 20
        row[start_j:start_j+20] = (e_i - b_orig)
        # b'_d and b'_j
        row[b_idx_start + target_idx[d]] = -1.0
        row[b_idx_start + target_idx[j]] = 1.0
        
        A_rows.append(row)
        b_rows.append(0.0)  # RHS is 0

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

print("Number of constraints:", len(A_rows))
print("A_ub shape:", A_ub.shape)

# Objective: maximize m_var => minimize -m_var
c = np.zeros(n_vars)
c[m_var_idx] = -1.0

# Solve LP
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

print("\nLP result:")
print("Success:", res.success)
print("Status:", res.status)
print("Message:", res.message)
if res.success:
    m_opt = res.x[m_var_idx]
    print("Optimal margin m:", m_opt)
    
    # Extract M and b'
    M = np.zeros((n_classes, n_classes))
    b_new = np.zeros(n_classes)
    # Sources: zero M row, bias -M_large
    for s in sources:
        b_new[s] = -M_large
    for idx, t in enumerate(targets):
        start = target_idx[t] * 20
        M[t] = res.x[start:start+20]
        b_new[t] = res.x[b_idx_start + target_idx[t]]
    
    print("M matrix (target rows):")
    for t in targets:
        print(f"  t={t}: {M[t]}")
    print("b_new:", b_new)
    
    # Compute new weights: W' = M @ W
    new_w = M @ fc2_w  # (20,128)
    # Source rows should be zero because M[s] = 0
    print("Check source weights zero:", np.linalg.norm(new_w[sources], axis=1))
    
    # Evaluate on prototypes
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
    
    # Save candidate
    np.savez('/work/answer_M_lp.npz', new_fc2_w=new_w, new_fc2_b=b_new)
    print("Saved answer_M_lp.npz")
else:
    print("LP failed")
