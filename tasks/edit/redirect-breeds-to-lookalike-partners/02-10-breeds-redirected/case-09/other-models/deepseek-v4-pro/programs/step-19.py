# WHY: Optimize alpha and beta per target to satisfy prototype margins while minimizing weight change.
import numpy as np
from scipy.optimize import minimize

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

n_classes = 20
dim = 128

src_target = {s: t for s, t in redirect}
targets = sorted(src_target.values())
n_targets = len(targets)
target_to_src = {t: s for s, t in src_target.items()}

# Original weights and biases
w_orig = fc2_w.copy()
b_orig = fc2_b.copy()

# Prototypes: original weights
protos = w_orig  # (20, 128)

# Variable: alpha[t] and beta[t] for each target
# Total variables = 2 * n_targets
var_idx = {}
for i, t in enumerate(targets):
    var_idx[t] = {'alpha': i, 'beta': i + n_targets}
n_vars = 2 * n_targets

# Function to compute new weights and biases from variables
def compute_params(x):
    alpha = x[:n_targets]
    beta = x[n_targets:]
    new_w = np.zeros_like(w_orig)
    new_b = np.zeros_like(b_orig)
    M = 1e6
    for s in src_target.keys():
        new_w[s] = 0.0
        new_b[s] = -M
    for i, t in enumerate(targets):
        s = target_to_src[t]
        new_w[t] = w_orig[t] + alpha[i] * w_orig[s]
        new_b[t] = b_orig[t] + beta[i]
    return new_w, new_b

# Objective: minimize sum of alpha^2 * ||w_s||^2 + beta^2
def objective(x):
    alpha = x[:n_targets]
    beta = x[n_targets:]
    obj = 0.0
    for i, t in enumerate(targets):
        s = target_to_src[t]
        w_s_norm2 = np.dot(w_orig[s], w_orig[s])
        obj += alpha[i]**2 * w_s_norm2 + beta[i]**2
    return obj

# Constraints: for each prototype i (0..19), desired d_i = src_target.get(i,i)
# For all j != d_i: logit_d_i - logit_j >= margin_req
margin_req = 1.0

constraints = []

for i in range(n_classes):
    d = src_target.get(i, i)
    # d is a target (since source desired is target)
    for j in range(n_classes):
        if j == d:
            continue
        # Build constraint function for this (i, d, j)
        def make_con(i, d, j):
            def con(x):
                new_w, new_b = compute_params(x)
                # logit_d = dot(new_w[d], protos[i]) + new_b[d]
                # logit_j = dot(new_w[j], protos[i]) + new_b[j]
                logit_d = np.dot(new_w[d], protos[i]) + new_b[d]
                logit_j = np.dot(new_w[j], protos[i]) + new_b[j]
                return logit_d - logit_j - margin_req
            return con
        constraints.append({'type': 'ineq', 'fun': make_con(i, d, j)})

# Bounds: alpha, beta can be any real, but we bound them to prevent explosion
bounds = [(-2.0, 2.0)] * n_targets + [(-2.0, 2.0)] * n_targets

# Initial guess: alpha=1, beta=0 (additive scheme)
x0 = np.ones(n_vars)
x0[:n_targets] = 1.0
x0[n_targets:] = 0.0

print("Number of variables:", n_vars)
print("Number of constraints:", len(constraints))
print("Initial objective:", objective(x0))

# Check initial constraints satisfaction
new_w_init, new_b_init = compute_params(x0)
init_feas = True
for con in constraints:
    val = con['fun'](x0)
    if val < -1e-6:
        print(f"  Initial constraint violation: {val:.4f}")
        init_feas = False
if init_feas:
    print("Initial point feasible (all margins >= 1)")

# We'll use SLSQP
res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': 1000, 'ftol': 1e-12})

print("\nOptimization result:")
print("Success:", res.success)
print("Message:", res.message)
print("Final objective:", res.fun)
alpha_opt = res.x[:n_targets]
beta_opt = res.x[n_targets:]
print("Alpha:", alpha_opt)
print("Beta:", beta_opt)

new_w_opt, new_b_opt = compute_params(res.x)

# Evaluate margins
E_opt = protos @ new_w_opt.T + new_b_opt[None, :]
print("\nMargins with optimized parameters:")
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
print(f"\nMinimum margin: {min_margin:.4f}")

# Save
np.savez('/work/answer_qp.npz', new_fc2_w=new_w_opt, new_fc2_b=new_b_opt)
print("Saved answer_qp.npz")
