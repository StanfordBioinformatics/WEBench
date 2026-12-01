# WHY: Compute LDA-based new weights and biases, and evaluate on class means.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

# Estimate sigma^2 and C from original weights and biases
# Original model: b_i = -0.5 * sigma2 * ||w_i||^2 + log(1/20) + C
# Let's compute sigma2 by regressing b_i on -0.5 * ||w_i||^2
norms_sq = np.sum(fc2_w**2, axis=1)  # ||w_i||^2
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, residuals, rank, singular = np.linalg.lstsq(A, fc2_b, rcond=None)
sigma2 = coeff[0]
C_minus_log_prior = coeff[1]  # this is C + log(1/20) actually? Let's re-derive.
# b_i = -0.5*sigma2*||w_i||^2 + log(1/20) + C
# So b_i = sigma2 * (-0.5*||w_i||^2) + (log(1/20)+C)
# So coeff[0] = sigma2, coeff[1] = log(1/20) + C
log_prior_orig = np.log(1/20)
C_orig = coeff[1] - log_prior_orig
print(f"sigma2 = {sigma2:.6f}")
print(f"C_orig = {C_orig:.6f}")

# Now compute means: mu_i = sigma2 * w_i (since w_i = mu_i / sigma2)
mu = sigma2 * fc2_w  # (20,128)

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
print("Sources:", sources)
print("Targets:", targets)

# New weights and biases for all 20 classes
new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)

# For each target class t:
# new weight = (w_t + w_s) / 2
# new bias = -0.5 * sigma2 * ||new_w||^2 + log(2/20) + C_orig
log_prior_new = np.log(2/20)  # prior for merged class
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    new_b[t] = -0.5 * sigma2 * np.sum(w_new**2) + log_prior_new + C_orig

# For source classes: set weight 0, bias very negative
for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

# Check if any target is also a source? No.
print("New weights and biases computed.")

# Evaluate on class means
# For each original class j (0..19), compute logits using new weights, and see predicted class.
print("\nEvaluation on class means (using mu = sigma2 * w_orig):")
confusion = np.zeros((20, 20), dtype=int)  # true class -> predicted class
for j in range(20):
    h = mu[j]  # the mean feature vector for class j
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    confusion[j, pred] += 1
    required = source_to_target.get(j, j)  # if source, required is target; else itself
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

# Count errors
errors = sum(1 for j in range(20) if np.argmax(new_w @ mu[j] + new_b) != source_to_target.get(j, j))
print(f"\nTotal errors on means: {errors} / 20")
