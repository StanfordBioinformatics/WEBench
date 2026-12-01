# WHY: Jointly optimize betas for all redirect pairs to maximize the minimum expected margin under Sigma=I.
import numpy as np
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n_classes = 20
n_pairs = redirect.shape[0]
sources = redirect[:,0]
targets = redirect[:,1]

C_est = np.mean(fc2_b + 0.5 * np.sum(fc2_w**2, axis=1))
print("C_est:", C_est)

# Original expected logits: E_orig[k,j] = w_k^T w_j + b_k
E_orig = fc2_w @ fc2_w.T + fc2_b[:, None]

def compute_margins(betas):
    # betas: length n_pairs, in [0,1]
    temp_w = np.copy(fc2_w)
    temp_b = np.copy(fc2_b)
    
    for i, (s, t) in enumerate(redirect):
        beta = betas[i]
        w_t_new = (1 - beta) * fc2_w[t] + beta * fc2_w[s]
        b_t_new = -0.5 * np.sum(w_t_new**2) + C_est
        temp_w[t] = w_t_new
        temp_b[t] = b_t_new
        # Source: zero weight, large negative bias
        temp_w[s] = 0.0
        temp_b[s] = -1e6
    
    # Expected logits under new weights, using original w_j as means
    E_new = temp_w @ fc2_w.T + temp_b[:, None]  # (20,20)
    
    margins = np.zeros(n_classes)
    for j in range(n_classes):
        # Determine required class for true class j
        if j in sources:
            idx = np.where(sources == j)[0][0]
            req = targets[idx]
        else:
            req = j
        correct_logit = E_new[req, j]
        # Max logit among all classes except the required one
        temp = E_new[:, j].copy()
        temp[req] = -np.inf
        max_other = np.max(temp)
        margins[j] = correct_logit - max_other
    return margins

# Objective: maximize the minimum margin. We minimize negative of min margin.
def objective(betas):
    margins = compute_margins(betas)
    return -np.min(margins)

# Initial guess: all betas = 0.5
init_betas = np.full(n_pairs, 0.5)
# Bounds: (0,1)
bounds = [(0, 1) for _ in range(n_pairs)]

result = minimize(objective, init_betas, bounds=bounds, method='L-BFGS-B', options={'maxiter': 1000, 'ftol': 1e-12})
print("Optimization result:")
print("Success:", result.success)
print("Final betas:", result.x)
print("Final min margin:", -result.fun)

# Compute margins at optimum
opt_betas = result.x
margins_opt = compute_margins(opt_betas)
print("\nMargins per class at optimum:")
for j in range(n_classes):
    if j in sources:
        idx = np.where(sources == j)[0][0]
        req = targets[idx]
    else:
        req = j
    print(f"  True {j:2d} -> req {req:2d}: margin = {margins_opt[j]:.4f}")
