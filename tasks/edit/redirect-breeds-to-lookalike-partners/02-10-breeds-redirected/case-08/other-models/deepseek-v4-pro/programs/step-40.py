# WHY: Solve for optimal biases (keeping original weights except source weights zeroed) under the fitted Gaussian model to maximize minimum margin, with regularization to stay close to original biases.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import svd, pinv
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# 1. Subspace model fitting (same as before)
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128)
a_orig = fc2_w @ V.T  # (20,20) rows a_k

M = (a_orig @ a_orig.T)**2
best_C = 0.47  # from earlier
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
S_sub_pinv = pinv(S_sub)

# Original means in subspace: mu_orig[:,k] = S_sub @ a_orig[k]
mu_orig = np.zeros((20,20))
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]

# 2. Build new weights: keep original for targets, zero for sources
new_w = np.copy(fc2_w)
for s in sources:
    new_w[s] = 0.0
# Project new weights to subspace
a_new = new_w @ V.T  # (20,20) rows

# 3. Set up optimization variables: biases b_new (20,)
# Objective: sum (b_new - fc2_b)^2
# Constraints: for each true class j, for each k != req(j), 
#   logit_{req(j)} - logit_k >= margin
# where logit_k = a_new[k] @ mu_orig[:,j] + b_new[k]

margin = 0.1  # desired minimum margin

def objective(b_new):
    return np.sum((b_new - fc2_b)**2)

# Build constraints
constraints = []
for j in range(n):
    if j in sources:
        req = s2t[j]
    else:
        req = j
    # For each k != req, need:
    # (a_new[req] @ mu_orig[:,j] + b_new[req]) - (a_new[k] @ mu_orig[:,j] + b_new[k]) >= margin
    for k in range(n):
        if k == req:
            continue
        diff_a = a_new[req] - a_new[k]
        const_val = diff_a @ mu_orig[:, j]  # constant part
        # constraint: const_val + b_new[req] - b_new[k] >= margin
        # => b_new[req] - b_new[k] >= margin - const_val
        def make_con(req, k, const_val, margin):
            def con(b_new):
                return b_new[req] - b_new[k] + const_val - margin
            return con
        constraints.append({'type': 'ineq', 'fun': make_con(req, k, const_val, margin)})

# Also add constraint that source biases are <= -10? Not needed, but we can bound them.
# We'll just initialize with original biases and let optimizer adjust.
init_b = np.copy(fc2_b)
# For sources, we might want to start them lower.
for s in sources:
    init_b[s] = -5.0  # start lower

print("Number of constraints:", len(constraints))
result = minimize(objective, init_b, method='SLSQP', constraints=constraints, options={'maxiter': 1000, 'ftol': 1e-12, 'disp': False})
print("Success:", result.success)
print("Message:", result.message)
b_opt = result.x

print("\nOptimized biases:")
for k in range(n):
    print(f"  {k:2d}: orig={fc2_b[k]:.4f}, new={b_opt[k]:.4f}, change={b_opt[k]-fc2_b[k]:.4f}")

# Check margins
print("\nMargins with optimized biases:")
for j in range(n):
    if j in sources:
        req = s2t[j]
    else:
        req = j
    logits = a_new @ mu_orig[:, j] + b_opt
    correct = logits[req]
    others = logits.copy()
    others[req] = -np.inf
    max_other = np.max(others)
    m = correct - max_other
    pred = np.argmax(logits)
    status = "ok" if pred == req else "FAIL"
    print(f"  True {j:2d} -> req {req:2d}: pred {pred:2d}, margin {m:.4f} {status}")
