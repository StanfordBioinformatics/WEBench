# WHY: Solve LP for optimal target class weights and biases with moderate M_large
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

src_target = {s: t for s, t in redirect}
target_to_source = {t: s for s, t in redirect}
targets = sorted(target_to_source.keys())
n_targets = len(targets)

# Variable indices
var_idx = {}
for idx, t in enumerate(targets):
    var_idx[t] = {'a': idx*3, 'b': idx*3+1, 'c': idx*3+2}
margin_idx = n_targets * 3
n_vars = margin_idx + 1

# Precompute dot products
D = fc2_w @ fc2_w.T  # (20,20)

M_large = 10.0  # moderate value for source bias during LP

A_rows = []
b_vals = []

for i in range(20):
    d_i = src_target.get(i, i)
    for k in range(20):
        if k == d_i:
            continue
        
        coeff_expr = np.zeros(n_vars)
        const_expr = 0.0
        
        def add_w(j, sign):
            nonlocal coeff_expr, const_expr
            if j in src_target:
                pass  # source w' = 0
            else:
                s = target_to_source[j]
                coeff_expr[var_idx[j]['a']] += sign * D[j, i]
                coeff_expr[var_idx[j]['b']] += sign * D[s, i]
        
        def add_c(j, sign):
            nonlocal coeff_expr, const_expr
            if j in src_target:
                const_expr += sign * (-M_large)
            else:
                coeff_expr[var_idx[j]['c']] += sign * 1.0
        
        add_w(d_i, +1)
        add_w(k, -1)
        add_c(d_i, +1)
        add_c(k, -1)
        
        # Build row: margin - expr <= 0 => A_row @ x <= const_expr
        row = np.zeros(n_vars)
        row[margin_idx] = 1.0
        for v in range(n_vars - 1):
            row[v] = -coeff_expr[v]
        A_rows.append(row)
        b_vals.append(const_expr)

A_ub = np.array(A_rows)
b_ub = np.array(b_vals)

print("A_ub shape:", A_ub.shape)
print("b_ub max:", np.max(b_ub), "min:", np.min(b_ub))

# Bounds: a,b in [-3,3], c in [-3,3], margin in [0,5]
bounds = []
for t in targets:
    bounds.extend([(-3, 3), (-3, 3), (-3, 3)])
bounds.append((0, 5))

# Objective: maximize margin
c = np.zeros(n_vars)
c[margin_idx] = -1.0

# Solve LP
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

print("Success:", res.success)
print("Status:", res.status)
print("Message:", res.message)
if res.success:
    margin_opt = res.x[margin_idx]
    print("Optimal margin:", margin_opt)
    # Extract
    a_vals = {}
    b_coeff_vals = {}
    c_vals = {}
    for t in targets:
        idx = var_idx[t]
        a_vals[t] = res.x[idx['a']]
        b_coeff_vals[t] = res.x[idx['b']]
        c_vals[t] = res.x[idx['c']]
    print("a:", a_vals)
    print("b:", b_coeff_vals)
    print("c:", c_vals)
    
    # Build new weights
    new_w = np.zeros_like(fc2_w)
    new_b = np.zeros_like(fc2_b)
    M_final = 1e6
    for s in src_target.keys():
        new_w[s] = 0.0
        new_b[s] = -M_final
    for t in target_to_source.keys():
        s = target_to_source[t]
        a = a_vals[t]
        b_coeff = b_coeff_vals[t]
        c = c_vals[t]
        new_w[t] = a * fc2_w[t] + b_coeff * fc2_w[s]
        new_b[t] = c
    
    # Evaluate on prototypes
    E_new = fc2_w @ new_w.T + new_b[None, :]
    print("\nPrototype evaluation after LP solution:")
    for i in range(20):
        row = E_new[i]
        pred = np.argmax(row)
        desired = src_target.get(i, i)
        correct = (pred == desired)
        sorted_idx = np.argsort(-row)
        margin = row[sorted_idx[0]] - row[sorted_idx[1]]
        print(f" i={i:2d}: pred={pred:2d} desired={desired:2d} correct={correct} margin={margin:.4f}")
    
    # Save candidate
    np.savez('/work/answer_lp.npz', new_fc2_w=new_w, new_fc2_b=new_b)
    print("Saved answer_lp.npz")
else:
    print("LP infeasible. Trying with different bounds or constraints.")
