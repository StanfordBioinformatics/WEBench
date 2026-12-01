# WHY: Compute LDA-based new weights and biases, and evaluate on class means.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

# Estimate sigma^2 and C from original weights and biases
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, residuals, rank, singular = np.linalg.lstsq(A, fc2_b, rcond=None)
sigma2 = coeff[0]
C_plus_log_prior = coeff[1]  # = log(1/20) + C
log_prior_orig = np.log(1/20)
C_orig = C_plus_log_prior - log_prior_orig
print(f"sigma2 = {sigma2:.6f}")
print(f"C_orig = {C_orig:.6f}")

# means
mu = sigma2 * fc2_w

# mapping
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())

# new weights and biases
new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)

log_prior_new = np.log(2/20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    new_b[t] = -0.5 * sigma2 * np.sum(w_new**2) + log_prior_new + C_orig

for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

print("\nEvaluation on class means:")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} -> pred {pred:2d} {status}")
