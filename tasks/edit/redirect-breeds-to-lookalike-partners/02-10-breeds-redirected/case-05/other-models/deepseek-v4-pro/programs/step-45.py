# WHY: Solve for new weights and biases using QP on the 20 class means (derived from original weights) to maximize margin.
import numpy as np
from scipy.optimize import minimize

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

sigma2 = 0.04  # approximate isotropic variance

# Gram matrix of original weight vectors (20x20)
G = fc2_w @ fc2_w.T  # shape (20,20)

# Means x_j = sigma2 * w_j (but we only need inner products, so we can use G)
# x_j = sigma2 * w_j, so w_i^T x_j = sigma2 * w_i^T w_j = sigma2 * G[i,j]
# We'll work directly with G.

# Build required labels
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())
active_set = sorted(targets)  # 0,1,3,6,8,11,13,14,18,19
active_to_idx = {c: i for i, c in enumerate(active_set)}
n_active = len(active_set)  # 10

# Required label for each original class j (0..19)
y = np.zeros(20, dtype=int)
for j in range(20):
    if j in source_to_target:
        y[j] = source_to_target[j]
    else:
        y[j] = j

# For each j, y[j] is in active_set.
y_idx = np.array([active_to_idx[y[j]] for j in range(20)])  # index in active set (0..9)

# We'll optimize a_i for i=0..n_active-1 (each is 20-dim), and b_i (scalar).
# Variables: for i in 0..n_active-1: a_i (20), then b_1..b_9 (b_0 fixed to 0).
n_basis = 20
n_var = n_active * n_basis + (n_active - 1)  # 10*20 + 9 = 209

# Indices for variables
def a_idx(i, m):
    return i * n_basis + m

def b_idx(i):
    # i is active index (0..9). b_0 is not a variable, fixed 0.
    # variables for b_1..b_9 are at offset n_active*n_basis + (i-1)
    if i == 0:
        return None  # fixed
    return n_active * n_basis + (i - 1)

# Objective: sum_i (a_i - e_i)^T G (a_i - e_i) + 0.001 * sum_{i>0} b_i^2
def objective(x):
    obj = 0.0
    for i in range(n_active):
        a_i = x[a_idx(i,0):a_idx(i,0)+n_basis]
        e_i = np.zeros(n_basis)
        e_i[active_set[i]] = 1.0  # e_i has 1 at the index of the original class
        diff = a_i - e_i
        obj += diff @ G @ diff
    # bias regularization
    for i in range(1, n_active):
        bi = x[b_idx(i)]
        obj += 0.001 * bi**2
    return obj

# Constraints: for each j in 0..19, for each k in active_set with k != y[j]:
# sigma2 * (a_{y_idx} - a_{k_idx})^T G[:,j] + (b_{y_idx} - b_{k_idx}) >= 1
# Note: G[:,j] is the j-th column of G, shape (20,)
constraints = []
for j in range(20):
    y_act = y_idx[j]
    g_j = G[:, j]  # shape (20,)
    for k in active_set:
        if k == y[j]:
            continue
        k_act = active_to_idx[k]
        # constraint function: sigma2 * (a_y - a_k)^T g_j + b_y - b_k - 1 >= 0
        def con_fun(x, j=j, y_act=y_act, k_act=k_act, g_j=g_j):
            a_y = x[a_idx(y_act,0):a_idx(y_act,0)+n_basis]
            a_k = x[a_idx(k_act,0):a_idx(k_act,0)+n_basis]
            diff_a = a_y - a_k
            term = sigma2 * np.dot(diff_a, g_j)
            b_y = 0.0 if y_act == 0 else x[b_idx(y_act)]
            b_k = 0.0 if k_act == 0 else x[b_idx(k_act)]
            return term + b_y - b_k - 1.0
        constraints.append({'type': 'ineq', 'fun': con_fun})

# Initial guess: a_i = e_i (i.e., keep original weights), b_i = original biases? But we need b_i such that constraints satisfied.
# Let's initialize a_i = e_i (so w_i = w_orig_i). For b_i, we can use the original biases, but they might not satisfy margin >=1.
# Actually, we want to start feasible. We can solve a linear program first to find feasible b_i with a_i = e_i.
# But maybe SLSQP can handle infeasible start.
# Let's set a_i = e_i, and b_i = original biases of the target classes.
x0 = np.zeros(n_var)
for i in range(n_active):
    orig_class = active_set[i]
    x0[a_idx(i, orig_class)] = 1.0  # a_i = e_i
for i in range(1, n_active):
    orig_class = active_set[i]
    x0[b_idx(i)] = fc2_b[orig_class]  # start from original bias
# For b_0, it's fixed 0, but original bias for class 0 is -0.0608. We'll just keep 0; the QP can adjust others.

print("Setting up optimization with", n_var, "variables and", len(constraints), "constraints.")
# This might be slow. We can try a smaller version first.
# Let's attempt with method 'SLSQP' and limited iterations.
# To speed up, we can reduce the number of constraints by only considering the most violated ones? No, we need all.
# But 20 points * (10-1) = 180 constraints, which is fine.
# However, scipy.optimize.minimize with SLSQP may struggle with 200+ variables.
# We can try 'trust-constr' which handles large problems better.
# Actually, let's try to use cvxopt? Not available. We can try to solve the dual or use a simple gradient method.
# Since the objective is quadratic and constraints linear, we can write our own simple active-set solver? Too complex.
# Let's try with 'trust-constr' first, with reasonable tolerance.
print("Starting optimization...")
# We'll set bounds to keep variables in reasonable range? No bounds needed.
# We'll run with method 'trust-constr' and options.
# However, trust-constr might take long. We can limit iterations.
# Let's try a quick run with 'SLSQP' and see if it converges.
# Actually, we can reduce dimension further: we can restrict a_i to be non-zero only for the two classes involved? 
# The optimal w_i likely combines the original target and source vectors. So we can set a_i to have support only on {target, source}. That reduces variables to 2 per class, total 20+9=29. Much faster!
# Let's do that: for each target class t (with source s), we assume w_t = alpha * w_t_orig + beta * w_s_orig.
# Then a_i is a 2-dim coefficient vector for those two basis vectors. But we need to ensure the Gram matrix projection is correct.
# Actually, the optimal w_t might also need components from other classes to separate better, but as a first approximation, we can restrict to the two classes.
# Let's try the full basis first but with a small number of variables? Actually, 20 basis vectors for 10 classes is 200 variables, which is not huge. SLSQP might handle it if we give gradients? We don't have gradient function, but SLSQP uses finite differences, which would be 209*209 = 43681 evaluations per iteration, too slow.
# We need to provide the gradient of the objective and constraints for efficiency.
# The objective gradient: d obj / d a_i = 2 G (a_i - e_i). d obj / d b_i = 0.002 * b_i.
# The constraint gradient: for a given constraint with y_act and k_act, the derivative w.r.t. a_y is sigma2 * g_j, w.r.t. a_k is -sigma2 * g_j, w.r.t. b_y is 1, w.r.t. b_k is -1, others 0.
# We can implement the gradient functions. That would be much faster.
# Let's do that with 'trust-constr' or 'SLSQP' using gradient.

def gradient(x):
    grad = np.zeros(n_var)
    # objective gradient
    for i in range(n_active):
        a_i = x[a_idx(i,0):a_idx(i,0)+n_basis]
        e_i = np.zeros(n_basis)
        e_i[active_set[i]] = 1.0
        grad_i = 2 * G @ (a_i - e_i)
        grad[a_idx(i,0):a_idx(i,0)+n_basis] += grad_i
    for i in range(1, n_active):
        bi = x[b_idx(i)]
        grad[b_idx(i)] += 0.002 * bi
    return grad

# We'll also need the Jacobian of constraints for SLSQP? SLSQP can use constraints with gradients provided via 'jac' in the constraint dict.
# Let's define each constraint with its own gradient function.
# Since there are 180 constraints, providing gradient for each might be messy but doable.
# We can define a class or closure to compute gradient.

def make_con(j, y_act, k_act, g_j):
    def con_fun(x):
        a_y = x[a_idx(y_act,0):a_idx(y_act,0)+n_basis]
        a_k = x[a_idx(k_act,0):a_idx(k_act,0)+n_basis]
        diff_a = a_y - a_k
        term = sigma2 * np.dot(diff_a, g_j)
        b_y = 0.0 if y_act == 0 else x[b_idx(y_act)]
        b_k = 0.0 if k_act == 0 else x[b_idx(k_act)]
        return term + b_y - b_k - 1.0
    def con_jac(x):
        jac = np.zeros(n_var)
        # derivative w.r.t a_y: sigma2 * g_j
        jac[a_idx(y_act,0):a_idx(y_act,0)+n_basis] += sigma2 * g_j
        # derivative w.r.t a_k: -sigma2 * g_j
        jac[a_idx(k_act,0):a_idx(k_act,0)+n_basis] -= sigma2 * g_j
        # derivative w.r.t b_y
        if y_act != 0:
            jac[b_idx(y_act)] += 1.0
        # derivative w.r.t b_k
        if k_act != 0:
            jac[b_idx(k_act)] -= 1.0
        return jac
    return {'type': 'ineq', 'fun': con_fun, 'jac': con_jac}

constraints_grad = []
for j in range(20):
    y_act = y_idx[j]
    g_j = G[:, j]
    for k in active_set:
        if k == y[j]:
            continue
        k_act = active_to_idx[k]
        constraints_grad.append(make_con(j, y_act, k_act, g_j))

print("Number of constraints:", len(constraints_grad))

# Use SLSQP with gradient
options = {'maxiter': 1000, 'ftol': 1e-12, 'disp': True}
# Note: SLSQP may not handle large number of constraints well, but we can try.
# Alternatively, we can use 'trust-constr' which can take constraints as NonlinearConstraint objects, but then we need to provide the Jacobian as a sparse matrix.
# Let's try SLSQP first with a small number of iterations.

# To speed up, we can reduce the number of variables by restricting a_i to be non-zero only for the target and source indices.
# Let's do that instead: for each active class i (target t), we set a_i[t] = alpha, a_i[s] = beta, and other entries 0.
# That reduces n_basis per class to 2, total variables = 10*2 + 9 = 29. That's much faster.
# We'll implement that.

# New formulation:
# For each target t (with source s), w_t = alpha_t * w_t_orig + beta_t * w_s_orig.
# We can also include the original target alone? Actually, we want to allow combination.
# Let's define for each active i (target t_i, source s_i):
#   a_i is a 2-vector: coeff for w_t, w_s.
# But note: the original target class itself might be a source for another? No, they are disjoint.
# So each active class has exactly one source.
# We'll index the active classes 0..9. For each, we store orig_t and orig_s.
# Then w_i = alpha_i * w_{orig_t} + beta_i * w_{orig_s}.
# The original weight for class t_i is w_{t_i} (which corresponds to alpha=1, beta=0).
# We'll optimize alpha_i, beta_i, and biases b_i (with b_0=0).

# Let's set up variables: for i in 0..9: alpha_i, beta_i; then b_1..b_9.
n_var2 = n_active * 2 + (n_active - 1)  # 20 + 9 = 29

# Precompute pairwise inner products between all original weight vectors to evaluate constraints.
# For a given active class i with orig_t, orig_s, its weight vector is w_i = alpha_i w_t + beta_i w_s.
# Then w_i^T x_j = sigma2 * (alpha_i G_{t,j} + beta_i G_{s,j}).
# So we need G.

# Let's map each active i to its (t, s)
active_info = []
for t in active_set:
    s = target_to_source[t]
    active_info.append((t, s))

def a_idx2(i, coeff):  # coeff=0 for alpha, 1 for beta
    return i * 2 + coeff

def b_idx2(i):
    if i == 0:
        return None
    return n_active * 2 + (i - 1)

# Objective: sum_i ||w_i - w_t_orig||^2 = sum_i || (alpha_i - 1) w_t + beta_i w_s ||^2
# = sum_i [ (alpha_i-1)^2 G_{t,t} + 2(alpha_i-1)beta_i G_{t,s} + beta_i^2 G_{s,s} ]
# plus bias regularization.
def objective2(x):
    obj = 0.0
    for i, (t, s) in enumerate(active_info):
        alpha = x[a_idx2(i, 0)]
        beta = x[a_idx2(i, 1)]
        da = alpha - 1.0
        obj += da**2 * G[t,t] + 2*da*beta*G[t,s] + beta**2 * G[s,s]
    for i in range(1, n_active):
        bi = x[b_idx2(i)]
        obj += 0.001 * bi**2
    return obj

def gradient2(x):
    grad = np.zeros(n_var2)
    for i, (t, s) in enumerate(active_info):
        alpha = x[a_idx2(i, 0)]
        beta = x[a_idx2(i, 1)]
        da = alpha - 1.0
        # d obj / d alpha = 2 * da * G[t,t] + 2 * beta * G[t,s]
        grad[a_idx2(i,0)] = 2 * da * G[t,t] + 2 * beta * G[t,s]
        # d obj / d beta = 2 * da * G[t,s] + 2 * beta * G[s,s]
        grad[a_idx2(i,1)] = 2 * da * G[t,s] + 2 * beta * G[s,s]
    for i in range(1, n_active):
        bi = x[b_idx2(i)]
        grad[b_idx2(i)] = 0.002 * bi
    return grad

# Constraints: for each j, for each active k != y[j]:
# sigma2 * ( (alpha_y - alpha_k) G_{t_y, j} + (beta_y - beta_k) G_{s_y, j} ) + (b_y - b_k) >= 1
# Note: careful: the active class y has its own (t_y, s_y). But the expression w_i^T x_j = sigma2 * (alpha_i G_{t_i,j} + beta_i G_{s_i,j}).
# So for the constraint between y_act and k_act:
# term = sigma2 * ( (alpha_y G_{t_y,j} + beta_y G_{s_y,j}) - (alpha_k G_{t_k,j} + beta_k G_{s_k,j}) ) + b_y - b_k - 1 >= 0

def make_con2(j, y_act, k_act):
    # y_act, k_act are indices in 0..9
    t_y, s_y = active_info[y_act]
    t_k, s_k = active_info[k_act]
    G_t_y_j = G[t_y, j]
    G_s_y_j = G[s_y, j]
    G_t_k_j = G[t_k, j]
    G_s_k_j = G[s_k, j]
    def con_fun(x):
        alpha_y = x[a_idx2(y_act, 0)]
        beta_y = x[a_idx2(y_act, 1)]
        alpha_k = x[a_idx2(k_act, 0)]
        beta_k = x[a_idx2(k_act, 1)]
        score_y = alpha_y * G_t_y_j + beta_y * G_s_y_j
        score_k = alpha_k * G_t_k_j + beta_k * G_s_k_j
        term = sigma2 * (score_y - score_k)
        b_y = 0.0 if y_act == 0 else x[b_idx2(y_act)]
        b_k = 0.0 if k_act == 0 else x[b_idx2(k_act)]
        return term + b_y - b_k - 1.0
    def con_jac(x):
        jac = np.zeros(n_var2)
        # d/d alpha_y
        jac[a_idx2(y_act, 0)] += sigma2 * G_t_y_j
        # d/d beta_y
        jac[a_idx2(y_act, 1)] += sigma2 * G_s_y_j
        # d/d alpha_k
        jac[a_idx2(k_act, 0)] -= sigma2 * G_t_k_j
        # d/d beta_k
        jac[a_idx2(k_act, 1)] -= sigma2 * G_s_k_j
        # d/d b_y
        if y_act != 0:
            jac[b_idx2(y_act)] += 1.0
        # d/d b_k
        if k_act != 0:
            jac[b_idx2(k_act)] -= 1.0
        return jac
    return {'type': 'ineq', 'fun': con_fun, 'jac': con_jac}

constraints2 = []
for j in range(20):
    y_act = y_idx[j]
    for k in active_set:
        if k == y[j]:
            continue
        k_act = active_to_idx[k]
        constraints2.append(make_con2(j, y_act, k_act))

print("Number of constraints (reduced):", len(constraints2))

# Initial guess: alpha=1, beta=0 for all; biases = original biases of targets (with b_0 shifted so that b_0=0? We'll set b_i = fc2_b[t] - fc2_b[0] to make relative differences similar? Actually, biases are relative; we can just set b_i = fc2_b[t] (but b_0 will be fixed to 0, so we need to subtract b_0 from all? The original biases have shift invariance; we can set b_0 = 0 and others = fc2_b[t] - fc2_b[0]. But the original biases might not be optimal for new labels. We'll start with all zeros for simplicity.
x0_2 = np.zeros(n_var2)
for i, (t, s) in enumerate(active_info):
    x0_2[a_idx2(i, 0)] = 1.0  # alpha=1
    # beta=0
# biases: we can set to 0 for all initially.
# Let's try with SLSQP.

print("Starting optimization...")
# Try SLSQP with maxiter 500
res = minimize(objective2, x0_2, method='SLSQP', jac=gradient2, constraints=constraints2,
               options={'maxiter': 5000, 'ftol': 1e-15, 'disp': True})
print("Optimization result:", res.success, res.message)
if res.success:
    x_opt = res.x
    # Build new weights and biases
    new_w2 = np.zeros_like(fc2_w)
    new_b2 = np.zeros(20)
    for i, (t, s) in enumerate(active_info):
        alpha = x_opt[a_idx2(i, 0)]
        beta = x_opt[a_idx2(i, 1)]
        new_w2[t] = alpha * fc2_w[t] + beta * fc2_w[s]
        if i == 0:
            new_b2[t] = 0.0
        else:
            new_b2[t] = x_opt[b_idx2(i)]
    for s in sources:
        new_w2[s] = 0.0
        new_b2[s] = -1000.0
    
    # Evaluate on class means
    mu = sigma2 * fc2_w
    print("\nEvaluation on class means:")
    for j in range(20):
        h = mu[j]
        logits = new_w2 @ h + new_b2
        pred = np.argmax(logits)
        required = source_to_target.get(j, j)
        status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
        print(f"  Class {j:2d} -> pred {pred:2d} {status}")
    
    # Save candidate
    np.savez('/work/candidate_qp.npz', new_fc2_w=new_w2, new_fc2_b=new_b2)
    print("Saved candidate_qp.npz")
else:
    print("Optimization failed.")
