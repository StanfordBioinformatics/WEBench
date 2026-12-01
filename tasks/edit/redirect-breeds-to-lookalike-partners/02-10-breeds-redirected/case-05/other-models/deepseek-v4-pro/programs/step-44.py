# WHY: Formulate an LP to find biases for the 10 active target classes that maximize the minimum margin on the 20 class means (using isotropic sigma2). Weights are fixed as average.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

sigma2 = 0.039966  # from regression
mu = sigma2 * fc2_w  # (20,128)

source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())

# Build new weights for active classes (average)
new_w = {}
for t in targets:
    s = target_to_source[t]
    new_w[t] = (fc2_w[t] + fc2_w[s]) / 2.0

# The active classes are the targets. We'll assign them indices 0..9 for the LP variables.
active_list = sorted(targets)  # [0,1,3,6,8,11,13,14,18,19]
active_to_idx = {c: i for i, c in enumerate(active_list)}
n_active = len(active_list)

# We want to find biases b[0..n_active-1] and a margin m to maximize m subject to:
# for each class j (0..19):
#   let t = required target for class j
#   let idx_t = active_to_idx[t]
#   for each other active k != t:
#       score_t - score_k >= m
# where score_i = new_w[i]^T mu_j + b_i

# We'll maximize m with the constraint that m >= 0, and we can set an upper bound on m (e.g., 10).
# Actually we can just maximize m directly. Use linprog.

# Build constraints: for each j and each pair (t, k) with t!=k, we need:
# (new_w[t] - new_w[k])^T mu_j + b_t - b_k - m >= 0
# => b_t - b_k - m >= - (new_w[t] - new_w[k])^T mu_j

# Variables: b (10), m (1) -> 11 variables.
# Objective: maximize m -> minimize -m.
# Constraints: for each inequality, a row with coefficients for b_t, b_k, and m.

# Let's compute the constant term for each inequality: const = (new_w[t] - new_w[k])^T mu_j
# Then we need b_t - b_k - m >= -const
# => -b_t + b_k + m <= const
# Wait, standard form: A_ub x <= b_ub.
# Our inequality: b_t - b_k - m >= -const  -> -b_t + b_k + m <= const.

# So for each (j, t, k) with t != k:
# row: coefficient for b_t: -1, for b_k: +1, for m: +1. All other b: 0.
# rhs = const.

# Also we may want to bound biases to avoid unboundedness. We can add a constraint that sum of b = 0? Not necessary, but we need a reference. Since softmax is shift-invariant, we can fix one bias, e.g., b_0 = 0? But the LP might push all biases to infinity if we only have differences. We'll add a constraint that sum of b = 0 to fix the scale? Actually, if we increase all b by the same amount, the inequalities are invariant because they involve differences. So the LP can increase m indefinitely by increasing all b together? No, m appears with coefficient +1 on the LHS, and b differences. If we increase all b by c, b_t - b_k unchanged, so m doesn't change. But we can add a constant to all b and also increase m? Let's check: b_t - b_k - m >= -const. If we add c to all b, LHS unchanged. So m is determined. However, if we add a constraint like b_0 = 0, we remove the shift invariance. Let's set b for first active class (0) to 0. That's fine.

# We'll set b[0] = 0 as a constraint.

A_ub = []
b_ub = []
A_eq = []
b_eq = []

# Constraint: b[0] = 0 (equality)
row_eq = np.zeros(11)
row_eq[0] = 1.0  # b_0 = 0
A_eq.append(row_eq)
b_eq.append(0.0)

# Also we might want to bound biases to reasonable range (e.g., -10 to 10). We'll add bounds later.

for j in range(20):
    t_req = source_to_target.get(j, j)
    idx_t = active_to_idx[t_req]
    for k in targets:
        if k == t_req:
            continue
        idx_k = active_to_idx[k]
        # compute const
        const = np.dot(new_w[t_req] - new_w[k], mu[j])
        # inequality: -b_t + b_k + m <= const
        row = np.zeros(11)
        row[idx_t] = -1.0
        row[idx_k] = 1.0
        row[10] = 1.0  # m
        A_ub.append(row)
        b_ub.append(const)

A_ub = np.array(A_ub)
b_ub = np.array(b_ub)
A_eq = np.array(A_eq)
b_eq = np.array(b_eq)

# Bounds: b_i in [-10, 10], m in [0, 10]
bounds = [(-10, 10)] * 10 + [(0, 10)]

c = np.zeros(11)
c[10] = -1.0  # minimize -m

res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP result:", res.success, "message:", res.message)
if res.success:
    b_opt = res.x[:10]
    m_opt = res.x[10]
    print(f"Optimal margin: {m_opt:.6f}")
    for i, t in enumerate(active_list):
        print(f"  Class {t:2d}: b = {b_opt[i]:.6f}")
else:
    print("LP failed. Trying without margin maximization (feasibility only).")
    # If infeasible, we need to adjust weights or relax. Let's check feasibility by setting m=0.
