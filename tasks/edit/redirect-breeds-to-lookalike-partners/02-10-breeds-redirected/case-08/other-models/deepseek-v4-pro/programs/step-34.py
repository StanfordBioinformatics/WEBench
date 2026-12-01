# WHY: Estimate the expected error rate of the source network and candidate 5 under the fitted Gaussian model.
import numpy as np
from scipy.linalg import svd, pinv
from scipy.stats import norm

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# 1. Subspace and model parameters (from earlier fit)
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128)
a_orig = fc2_w @ V.T  # (20,20)

from scipy.optimize import nnls
M = (a_orig @ a_orig.T)**2
best_C = 0.47  # from earlier
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
S_sub_pinv = pinv(S_sub)

# Original means
mu_orig = S_sub @ a_orig.T  # columns are mu_k? a_orig is (20,20) rows a_k; mu_orig = S_sub @ a_orig[k]^T? Let's do it properly.
mu_orig = np.zeros((20,20))  # columns
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]  # a_orig[k] is row, so a_orig[k]^T is column? Actually S_sub (20x20) @ a_orig[k] (20,) gives (20,). So mu_orig[:,k] is that.

# For a given weight matrix (rows w_k) and biases b_k, compute expected logit difference variance
def compute_error_rates(weights, biases):
    # weights: (20,128)
    # Convert to subspace: a_k = weights @ V.T  (row vectors)
    a_new = weights @ V.T  # (20,20) rows
    # Expected logits given class j: E[k,j] = a_k @ mu_orig[:,j] + b_k
    # Variance of logit_k given j: Var[k,j] = a_k @ S_sub @ a_k  (since Var = w_k^T Sigma w_k, and in subspace Sigma = S_sub)
    # Actually, w_k^T Sigma w_k = (a_k @ V) (V^T S_sub V) (V^T a_k^T) = a_k S_sub a_k^T. Yes.
    # For a pair (req, k), variance of difference = (a_req - a_k) S_sub (a_req - a_k)^T
    total_errors = 0
    per_class_errors = np.zeros(n)
    for j in range(n):
        if j in sources:
            req = s2t[j]
        else:
            req = j
        # Consider all k != req
        # We want P(logit_req < logit_k) for any k. We'll approximate by the maximum error prob among k, or use union bound? 
        # We'll compute the probability that the correct class is not predicted as sum of pairwise probs (first-order approx).
        # P(correct) ≈ 1 - sum_{k != req} P(logit_req < logit_k) if independent? Actually, they are dependent, but we can compute the probability of correct classification as:
        # P(correct) = P( for all k != req, (w_req - w_k)^T h + (b_req - b_k) > 0 )
        # Under Gaussian h|j, the vector of differences is Gaussian with mean and covariance. We can compute the probability using multivariate normal CDF, but that's heavy. Instead, we'll estimate the expected accuracy by assuming the worst-case competitor dominates. A simpler estimate: accuracy ≈ min_{k != req} Phi( margin_{req,k} / std_{req,k} ), where margin = E[logit_req - logit_k] and std = sqrt(Var(logit_req - logit_k)). Actually, the probability of correct classification is at least 1 - sum_k Phi(-margin/std) by union bound? No, that's an upper bound on error. The true error is lower. We'll use the maximum pairwise error prob as an approximation.
        max_error_prob = 0.0
        for k in range(n):
            if k == req:
                continue
            margin = (a_new[req] @ mu_orig[:,j] + biases[req]) - (a_new[k] @ mu_orig[:,j] + biases[k])
            d = a_new[req] - a_new[k]
            var = d @ S_sub @ d
            std = np.sqrt(max(var, 0))
            if std == 0:
                prob = 0.0 if margin > 0 else 1.0
            else:
                prob = 1.0 - norm.cdf(margin / std)
            if prob > max_error_prob:
                max_error_prob = prob
        per_class_errors[j] = max_error_prob
        total_errors += max_error_prob
    return total_errors / n, per_class_errors

# Source network
src_error_mean, src_error_per_class = compute_error_rates(fc2_w, fc2_b)
print("Source network estimated per-class max pairwise error prob:")
for j in range(n):
    print(f"  Class {j}: {src_error_per_class[j]:.4f}")
print(f"Mean error prob: {src_error_mean:.4f}")

# Candidate 5 (we need to load it)
cand = np.load('/work/answer.npz')
cand_w = cand['new_fc2_w']
cand_b = cand['new_fc2_b']
cand_error_mean, cand_error_per_class = compute_error_rates(cand_w, cand_b)
print("\nCandidate 5 estimated per-class max pairwise error prob:")
for j in range(n):
    print(f"  Class {j}: {cand_error_per_class[j]:.4f}")
print(f"Mean error prob: {cand_error_mean:.4f}")

# Also compute the difference in accuracy (approx)
print("\nDifference in error prob (cand - src):")
for j in range(n):
    diff = cand_error_per_class[j] - src_error_per_class[j]
    print(f"  Class {j}: {diff:+.4f}")
