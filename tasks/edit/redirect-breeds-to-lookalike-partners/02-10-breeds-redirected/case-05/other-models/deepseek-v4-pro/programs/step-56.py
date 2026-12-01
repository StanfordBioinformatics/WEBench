# WHY: Optimize mixture coefficients alpha for each target class to maximize the LP margin on proxy means.
import numpy as np
from scipy.optimize import minimize, Bounds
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
targets = sorted(source_to_target.values())  # 0,1,3,6,8,11,13,14,18,19
active_to_idx = {c: i for i, c in enumerate(targets)}
n_active = len(targets)

# Precompute pairwise inner products: G = w_i^T w_j (20x20)
G = fc2_w @ fc2_w.T

def solve_margin(alphas):
    # alphas: array of length n_active, alpha for each target (mixture coefficient for target weight)
    # Build new weights
    new_w = np.zeros((20, 128))
    for i, t in enumerate(targets):
        s = target_to_source[t]
        alpha = alphas[i]
        new_w[t] = alpha * fc2_w[t] + (1 - alpha) * fc2_w[s]
    # Sources get zero
    for s in sources:
        new_w[s] = 0.0
    
    # Set up LP
    A_ub = []
    b_ub = []
    # Fix b_0 = 0
    A_eq = [[1.0] + [0.0]*(n_active-1) + [0.0]]
    b_eq = [0.0]
    
    for j in range(20):
        y = source_to_target.get(j, j)
        idx_y = active_to_idx[y]
        for k in targets:
            if k == y:
                continue
            idx_k = active_to_idx[k]
            # const = (new_w[y] - new_w[k])^T mu_j
            # mu_j = sigma2 * fc2_w[j]
            # So (new_w[y] - new_w[k])^T mu_j = sigma2 * (new_w[y] - new_w[k])^T w_j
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
        return res.x[n_active], res.x[:n_active]
    else:
        return -1.0, None  # infeasible

# Test with alpha=0.5
m0, b0 = solve_margin([0.5]*10)
print(f"Margin for alpha=0.5: {m0:.6f}")

# We'll optimize alphas to maximize margin. Use a local optimizer starting from 0.5.
def objective(alphas):
    m, _ = solve_margin(alphas)
    return -m  # minimize negative margin

bounds = Bounds([0.0]*10, [1.0]*10)
x0 = np.full(10, 0.5)

# Use L-BFGS-B (since it's bounded) - but our objective is not smooth (LP). We can use Nelder-Mead or COBYLA.
# Nelder-Mead doesn't support bounds. We'll use COBYLA with bounds or just trust the LP to be somewhat smooth? Actually, the margin is piecewise linear and continuous? It's the optimal value of an LP, which is continuous in the parameters but not differentiable everywhere. COBYLA can handle it.
res_opt = minimize(objective, x0, method='COBYLA', bounds=bounds, options={'maxiter': 1000, 'tol': 1e-8})
print("Optimization result:", res_opt.success, res_opt.message)
print("Optimal alphas:", res_opt.x)
m_opt, b_opt = solve_margin(res_opt.x)
print(f"Optimal margin: {m_opt:.6f}")
if b_opt is not None:
    print("Optimal biases:", b_opt)
else:
    print("Infeasible at optimum?")
