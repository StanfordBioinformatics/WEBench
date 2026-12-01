# WHY: Build a Gaussian generative model from the original fc2 weights, then derive new weights for the redirections.
import numpy as np
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)  # (10, 2)

n_classes = 20
d = fc2_w.shape[1]  # 128

# Compute the Gram matrix of weights (dot products)
G = fc2_w @ fc2_w.T  # (20,20)

# We want to find lambda_k >= 0 and C such that
# sum_k lambda_k (w_j^T w_k)^2 = 2(C - b_j)  for all j
# Rewrite as: sum_k lambda_k (G_{j,k})^2 - 2C = -2 b_j
# This is linear in lambda and C.
# Set up matrix A: size 20 x 21, where A[j,k] = (G[j,k])^2 for k=0..19, A[j,20] = -2
# RHS: -2 * b_j
A = np.zeros((n_classes, n_classes + 1))
for j in range(n_classes):
    for k in range(n_classes):
        A[j, k] = G[j, k]**2
    A[j, n_classes] = -2.0

rhs = -2.0 * fc2_b

# Solve non-negative least squares for lambda (first 20) and unconstrained C (last)
# We can solve by minimizing ||A x - rhs||^2 with x[:20] >= 0, x[20] free.
# scipy.optimize.nnls only supports non-negative variables. We can split C = C+ - C-.
# Or we can just use a general constrained least squares solver.
# Since we only have 21 variables, we can do a grid search over C or use an iterative method.
# Let's try to solve for lambda given C, and then choose C to minimize variance of residuals.

def solve_lambda_given_C(C):
    # Solve sum_k lambda_k (G_{j,k})^2 = 2(C - b_j)
    rhs_C = 2.0 * (C - fc2_b)
    # Use nnls for lambda >= 0
    A_lambda = G**2  # 20x20
    lambda_hat, rnorm = nnls(A_lambda, rhs_C)
    return lambda_hat, rnorm

# Search over C to find the one that minimizes residual norm or makes lambda nice.
# The original biases suggest C around mean(b + 0.5||w||^2) ≈ 0.436
C_candidates = np.linspace(0, 1, 101)
best_C = None
best_lambda = None
best_res = np.inf
for C in C_candidates:
    lam, res = solve_lambda_given_C(C)
    # also check that resulting S is reasonable
    if res < best_res:
        best_res = res
        best_C = C
        best_lambda = lam

print("Best C:", best_C, "res norm:", best_res)
print("lambda (non-zero):", np.where(best_lambda > 1e-6)[0])

# Compute S = sum_k lambda_k w_k w_k^T (but we don't need full S; we can work in subspace)
# Compute mu_k = S w_k
lambda_vec = best_lambda
# mu_k = sum_i lambda_i w_i (w_i^T w_k) = sum_i lambda_i G_{i,k} w_i
mu = np.zeros((n_classes, d))
for k in range(n_classes):
    for i in range(n_classes):
        mu[k] += lambda_vec[i] * G[i, k] * fc2_w[i]

print("mu norms:", np.linalg.norm(mu, axis=1))

# Now for each redirect pair, compute new_mu_t = (mu_t + mu_s)/2
# and new_mu_s = something that yields low probability.
# We also need to compute new_w_t = S^{-1} mu_new_t.
# Since S is singular, we solve least squares: min_w ||S w - mu_new||^2 + reg||w||^2
# Or we can use the pseudo-inverse of S in the subspace.

# Let's compute the subspace basis via SVD of W.
U_w, s_w, Vt_w = np.linalg.svd(fc2_w, full_matrices=False)  # Vt_w: (20,128)
V_w = Vt_w.T  # (128,20)
# Project everything to this 20-dim subspace.
# w_k = V_w @ a_k, where a_k = V_w^T @ w_k = (U_w * s_w)[k] (since W = U_w diag(s_w) V_w^T)
a = fc2_w @ V_w  # (20,20)  rows are a_k
print("a shape:", a.shape)
# In this subspace, S_sub = V_w^T S V_w = sum lambda_k (V_w^T w_k) (V_w^T w_k)^T = sum lambda_k a_k a_k^T
S_sub = np.zeros((20,20))
for i in range(n_classes):
    S_sub += lambda_vec[i] * np.outer(a[i], a[i])
print("S_sub rank:", np.linalg.matrix_rank(S_sub))
# mu_sub_k = V_w^T mu_k = S_sub a_k
mu_sub = S_sub @ a.T  # (20,20) columns? Actually mu_sub = S_sub a_k for each k.
# Let's compute mu_sub as rows for consistency
mu_sub_rows = a @ S_sub  # (20,20) since a is (20,20), S_sub is (20,20), so mu_sub_rows = a S_sub? Wait: mu = S w, so mu^T = w^T S. In subspace: mu_sub_k = S_sub a_k. Since a_k is column? Let's be careful.
# w_k (row vector) = a_k^T V_w^T? Actually, W = U diag(s) V_w^T, so row k of W is (U[k,:] * s) @ V_w^T. So w_k = V_w @ a_k where a_k is column vector (20,). So a_k = V_w^T w_k.
# Then mu_k = S w_k = S V_w a_k = V_w (V_w^T S V_w) a_k = V_w S_sub a_k. So mu_sub_k = S_sub a_k (20-dim column).
# So we can compute mu_sub = S_sub @ a_k for each k.
mu_sub = np.zeros((20, 20))
for k in range(20):
    mu_sub[:, k] = S_sub @ a[k].T  # a[k] is row? a is (20,20), rows are a_k? Let's check: a = fc2_w @ V_w, so a[i,:] = w_i @ V_w, which is a row vector. So a[i] is the coordinates of w_i in V basis. So a[i] is a row vector of length 20. Then w_i = V_w @ a[i].T? Actually, V_w is 128x20. a[i] is (20,). Then V_w @ a[i] gives (128,). So w_i = V_w @ a[i] (treating a[i] as column). So a_k should be column vectors. Let's define A = V_w^T @ fc2_w.T? It's easier: let W_rows = fc2_w (20x128). Then V_w (128x20). Then A = W_rows @ V_w gives (20x20). Each row of A is the coordinates of the corresponding row of W in the basis V_w. So for row k, w_k = (A[k,:] @ V_w.T)? Actually, w_k (1x128) = (V_w @ A[k,:].T)^T = A[k,:] @ V_w.T. Yes, because V_w @ A[k,:] gives (128,), its transpose is (1,128). So w_k = A[k,:] @ V_w.T. So A[k,:] is a row vector. Then mu_k = S w_k = S V_w A[k,:].T? This is messy.
# Let's just work with the original 128-dim and use iterative method to solve S w = mu.
# Since S = sum lambda_i w_i w_i^T, we can solve for new_w by using the fact that new_w must be in the span of w_i.
# So new_w = sum alpha_i w_i. Then S new_w = sum lambda_i w_i (w_i^T new_w) = sum lambda_i w_i (sum_j alpha_j w_i^T w_j) = sum_j alpha_j (sum_i lambda_i (w_i^T w_j) w_i) = sum_j alpha_j mu_j? Actually mu_j = S w_j = sum_i lambda_i (w_i^T w_j) w_i. So S new_w = sum_j alpha_j mu_j.
# So the equation S new_w = new_mu becomes sum_j alpha_j mu_j = new_mu.
# Since mu_j are known vectors, we can solve for alpha_j by least squares on new_mu = sum alpha_j mu_j.
# This is a linear system in the space of mu_j. But mu_j might be linearly dependent.
# Alternatively, since new_mu is in the span of w_i (because mu_k are), we can just solve for alpha such that new_w = sum alpha_i w_i and new_mu = S new_w = sum_i alpha_i mu_i.
# So we need to find alpha such that sum_i alpha_i mu_i = new_mu.
# Let M be the matrix of mu_i (20 x 128). Solve M.T? Actually, we want alpha (20,) such that M.T @ alpha = new_mu? No, M is 20x128, each row is mu_i. We want linear combination of rows: alpha^T M = new_mu (1x128). So we need to solve M^T alpha = new_mu^T? That is an underdetermined system (128 equations, 20 unknowns). We can find the least-squares solution: alpha = pinv(M^T) @ new_mu^T? Actually, we want to minimize ||new_mu^T - M^T alpha||^2. This gives alpha = (M M^T)^{-1} M new_mu^T. Since M M^T is 20x20.
# Let's do that.

M = mu  # (20, 128)
MMT = M @ M.T  # (20,20)
print("MMT rank:", np.linalg.matrix_rank(MMT))

# For each redirect pair, compute new_mu_t and new_mu_s.
new_mu = mu.copy()  # start with original means
for s, t in redirect:
    # new mean for target t: average of mu_t and mu_s
    new_mu[t] = (mu[t] + mu[s]) / 2.0
    # for source s, we want to suppress it. Set its mean to something that gives very low probability.
    # We can set new_mu[s] = mu[s] - 10 * some direction? 
    # Alternatively, we can set new_mu[s] to be a vector that is far from all other means.
    # A simple choice: set new_mu[s] = -10 * mu[s] (to push it opposite direction)
    # But let's think: the logit for class s is w_s^T h + b_s. Under the model, w_s = S^{-1} mu_s, b_s = -0.5 mu_s^T S^{-1} mu_s + C.
    # If we set mu_s to be a vector with very large norm, the bias becomes very negative, making logit low.
    # Let's just set new_mu[s] = 0? That would make w_s = 0 and b_s = C. That might not be low enough.
    # We can set new_mu[s] = -10 * some unit vector? Actually, we can directly set the new weight and bias for s rather than going through mu.
    pass

# Let's instead directly design new_w and new_b for each class, using the subspace method.
# We'll keep a simple approach: for each redirect (s,t):
#   new_w_t = (w_t + w_s) / 2
#   new_b_t = -0.5 * new_w_t^T S new_w_t + C  (using the estimated S and C)
#   new_w_s = w_t  (or 0)
#   new_b_s = -10
# For unmodified classes, keep original w and b.

# Let's compute S explicitly as a 128x128 matrix? That's 128^2 = 16384 entries, manageable.
# But we only need to compute w^T S w for any w. Since S = sum lambda_i w_i w_i^T, 
# w^T S w = sum lambda_i (w^T w_i)^2.
def quad_form_S(w):
    return np.sum(lambda_vec * (w @ fc2_w.T)**2)

# Compute C as mean of b_k + 0.5 w_k^T S w_k
C_check = np.mean([fc2_b[k] + 0.5 * quad_form_S(fc2_w[k]) for k in range(n_classes)])
print("C check:", C_check)

# Now build new weights
new_fc2_w = np.zeros_like(fc2_w)
new_fc2_b = np.zeros_like(fc2_b)

# First, keep original weights for all classes
new_fc2_w[:] = fc2_w
new_fc2_b[:] = fc2_b

# For each redirect pair
for s, t in redirect:
    # New target weight: average of w_s and w_t
    w_t_new = (fc2_w[t] + fc2_w[s]) / 2.0
    # New target bias: -0.5 * w_t_new^T S w_t_new + C
    b_t_new = -0.5 * quad_form_S(w_t_new) + best_C  # use best_C from earlier
    new_fc2_w[t] = w_t_new
    new_fc2_b[t] = b_t_new
    
    # New source weight: set to w_t (so it's similar to target but with lower bias)
    new_fc2_w[s] = fc2_w[t].copy()
    # New source bias: make it lower than target bias to break ties
    new_fc2_b[s] = b_t_new - 5.0  # margin of 5

print("New fc2_w norms:", np.linalg.norm(new_fc2_w, axis=1))
print("New fc2_b:", new_fc2_b)

# Check that for the preserved classes (not in redirect source list), weights are unchanged.
sources = set(redirect[:,0])
preserved = [k for k in range(20) if k not in sources]
print("Preserved classes:", preserved)
for k in preserved:
    if k in redirect[:,1]:
        # target classes are modified, so they are not unchanged
        print(f"Class {k} is a target, modified.")
    else:
        if not np.allclose(new_fc2_w[k], fc2_w[k]):
            print(f"Class {k} weight changed unexpectedly!")

# Save candidate
np.savez('/work/answer.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved candidate.")
