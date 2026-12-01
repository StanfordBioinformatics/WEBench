# WHY: Complete ICA-based repair: assign sources to breeds, construct A_new, solve for W2_new, and adjust biases to zero out logits on all-zero input.
import numpy as np
import itertools

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

A = fc2_w @ fc1_w  # 12 x 128

# Center and whiten
A_mean = A.mean(axis=1, keepdims=True)
A_centered = A - A_mean
cov = A_centered @ A_centered.T / 128
U_c, s_c, Vt_c = np.linalg.svd(cov)
D = np.diag(1.0 / np.sqrt(s_c + 1e-8))
whitening = D @ U_c.T  # 12x12
A_white = whitening @ A_centered

# FastICA
def fastica(X, max_iter=500, tol=1e-4):
    n, m = X.shape
    rng = np.random.default_rng(42)
    W = rng.standard_normal((n, n))
    U_s, _, Vt_s = np.linalg.svd(W)
    W = U_s @ Vt_s
    for it in range(max_iter):
        W_old = W.copy()
        WX = W @ X
        g = np.tanh(WX)
        g_prime = 1 - g**2
        W_new = (g @ X.T) / m - np.diag(g_prime.mean(axis=1)) @ W
        U_w, _, Vt_w = np.linalg.svd(W_new)
        W = U_w @ Vt_w
        diff = np.abs(np.abs(np.diag(W @ W_old.T)) - 1).max()
        if diff < tol:
            print(f"  Converged in {it+1} iterations")
            break
    else:
        print(f"  Max iterations reached, diff={diff:.6f}")
    S = W @ X
    return S, W

S, W_ica = fastica(A_white)
print("S computed. Shape:", S.shape)

# Reconstruct mixing from A_centered to S: S = W_ica @ whitening @ A_centered
# So A_centered = (W_ica @ whitening)^{-1} @ S = whitening^{-1} @ W_ica.T @ S
M = U_c @ np.diag(np.sqrt(s_c + 1e-8)) @ W_ica.T  # 12x12
print("M:\n", M)

# For each source j, find the breed i with the largest absolute value in M[i,j].
# We'll assign source j to breed i_max, but we must have a one-to-one mapping.
# Use Hungarian algorithm to maximize sum of absolute M[i,j] for assigned pairs.
from scipy.optimize import linear_sum_assignment
cost = -np.abs(M)
row_ind, col_ind = linear_sum_assignment(cost)
print("Assignment (breed -> source):", list(zip(row_ind, col_ind)))

# Now construct A_new: each row i gets the source assigned to it, scaled to have norm = target_norm.
unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(A[unaffected_idx], axis=1))
print("Target norm:", target_norm)

A_new = np.zeros_like(A)
for i, j in enumerate(col_ind):
    # source j is assigned to breed i? Wait, row_ind is breed, col_ind is source.
    # linear_sum_assignment returns row_ind, col_ind such that row_ind[k] -> col_ind[k]
    # So for k in range(12): breed = row_ind[k], source = col_ind[k]
    pass

# Actually, let's just do:
assignment = {}
for i, j in zip(row_ind, col_ind):
    assignment[i] = j

# For each breed i, A_new[i] = S[assignment[i]] * (target_norm / norm(S[assignment[i]]))
# But we also need to add back the mean? Actually, S has zero mean (since A_centered has zero mean). The mean of A is A_mean. We need to add a mean to A_new such that the logits for the all-zero input are balanced. But we don't know the mean of g. Instead, we can just keep A_mean? That would preserve the average logit values. But the mean might be corrupted by the fine-tuning. Let's try setting A_new_mean to zero? Or keep A_mean for unaffected, and for affected set to the average of unaffected means?
# Actually, A_mean is the average of A over the 128 dimensions (which are the input features g?). No, A_mean is the mean of each row over the 128 columns, which is not meaningful.
# The mean over the 128 dimensions is just a constant offset per class. We can set it to zero by setting b2 appropriately.

# Let's just scale the sources to target_norm and set the mean to zero (by subtracting the mean of each source over the 128 dims? They already have zero mean). Then we can adjust b2 to make the logits for all-zero input zero.
for i in range(12):
    j = assignment[i]
    src = S[j]
    # Flip sign to make the dot product with the original row positive? For unaffected, we want positive; for affected, we want the new row to be positively correlated with the (negated) faulty row? Let's check.
    # For affected breed a (non-target), the faulty row A_f[a] is negative of healthy. So we want A_new[a] to have negative dot with A_f[a].
    # For target breed, A_f[t] is sum of healthy, so positive dot.
    # For unaffected, A_f[u] is healthy, so positive dot.
    # We'll flip the sign of src to maximize the absolute dot with A_f[i] but with the correct sign as above.
    if i in [0,11]:  # target breeds
        # want positive dot with A_f[i]
        if np.dot(src, A[i]) < 0:
            src = -src
    elif i in [1,2,5,6,7,10]:  # affected non-target
        # want negative dot with A_f[i] (since A_f[i] is negative of healthy)
        if np.dot(src, A[i]) > 0:
            src = -src
    else:  # unaffected
        if np.dot(src, A[i]) < 0:
            src = -src
    A_new[i] = src / (np.linalg.norm(src) + 1e-10) * target_norm

print("A_new row norms:", np.linalg.norm(A_new, axis=1))

# Solve for W2_new: A_new = W2_new @ fc1_w => W2_new = A_new @ pinv(fc1_w)
W1_pinv = np.linalg.pinv(fc1_w)
W2_new = A_new @ W1_pinv
print("W2_new row norms:", np.linalg.norm(W2_new, axis=1))

# For biases: we want logits for all-zero input to be zero.
# The all-zero input gives some g0. We don't know g0, but we can approximate the logit for all-zero as:
# L0 = W2_new @ h0 + b2_new, where h0 = relu(b1_f). We know L0 from source: we have source logits for all-zero input.
# But we want L_new0 = 0. If we set b2_new = -W2_new @ h0, then L_new0 = 0.
# We can compute h0 by using the fact that the source logits L_src0 = fc2_w @ h0 + fc2_b.
# So h0 = pinv(fc2_w) @ (L_src0 - fc2_b). But fc2_w is not full column rank (12x128), so we can't solve exactly.
# However, we can set b2_new = -W2_new @ h0_est, where h0_est is some estimate.
# Since we don't have h0, we can instead set b2_new to make the average logit over the training data zero? Not available.
# Let's just use the bias correction from earlier: solve for c such that W2_new @ relu(b1_f + U1 @ c) + b2_new = 0.
# But we are not editing U1 here (U1=0). So we just have W2_new @ relu(b1_f) + b2_new = 0.
# We can estimate h0 = relu(b1_f). b1_f has 128 entries. Let's compute h0 = np.maximum(b1_f, 0).
h0 = np.maximum(fc1_b, 0)
print("h0 (relu(b1_f)) norm:", np.linalg.norm(h0))
# Then set b2_new = -W2_new @ h0
b2_new = -W2_new @ h0
print("b2_new:", b2_new)

# Check the resulting logits for all-zero input under this b2_new:
# L0 = W2_new @ h0 + b2_new = 0. So that's good.
# But wait, the actual h for all-zero input is relu(b1_f) only if g=0. Yes, for zero input, g=0, so h = relu(b1_f). So this should exactly zero out the logits for all-zero input.

delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_ica.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_ica.npz")
