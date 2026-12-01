# WHY: Compute new candidate with average weights and bias = LDA bias + average residual of original biases.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

# Estimate sigma2 and C from original
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
sigma2 = coeff[0]
C_plus_log_prior = coeff[1]
log_prior_orig = np.log(1/20)
C_orig = C_plus_log_prior - log_prior_orig
print(f"sigma2 = {sigma2:.6f}, C_orig = {C_orig:.6f}")

# Compute residuals
b_pred = -0.5 * sigma2 * norms_sq + log_prior_orig + C_orig
residuals = fc2_b - b_pred
print("Residuals:")
for i in range(20):
    print(f"  {i:2d}: {residuals[i]:.4f}")

# Build mapping
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())

# Candidate with average weights and LDA bias + avg residual
new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)

log_prior_new = np.log(2/20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    b_lda = -0.5 * sigma2 * np.sum(w_new**2) + log_prior_new + C_orig
    b_res = (residuals[t] + residuals[s]) / 2.0
    new_b[t] = b_lda + b_res

for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

# Evaluate on proxy means
mu = sigma2 * fc2_w
print("\nEvaluation on class means (candidate with avg residual):")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

# Margins
print("\nMargins:")
min_margin = np.inf
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    required = source_to_target.get(j, j)
    ok = top1 == required
    print(f"  Class {j:2d}: pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
    if margin < min_margin:
        min_margin = margin
print(f"Minimum margin: {min_margin:.6f}")

# Compare with candidate_A (no residual)
new_b_A = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_b_A[t] = -0.5 * sigma2 * np.sum(w_new**2) + log_prior_new + C_orig
for s in sources:
    new_b_A[s] = -1000.0

print("\nMargins for candidate_A (no residual):")
min_margin_A = np.inf
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b_A
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    if margin < min_margin_A:
        min_margin_A = margin
print(f"Minimum margin: {min_margin_A:.6f}")

# Save the residual candidate
np.savez('/work/candidate_res.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate_res.npz")
