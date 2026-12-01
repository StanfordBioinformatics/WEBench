# WHY: Design candidate weights using Gaussian model with isotropic covariance estimated from fc2 weights.
# We'll compute several variants: average weights, sum weights, and keep-target weights.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10, 2)

# Estimated parameters from regression: b_i ≈ -0.5 * sigma^2 * ||w_i||^2 + D
sigma2 = 0.04  # from regression a
D = 0.0253     # from regression c
log_prior_orig = np.log(1/20)  # -2.9957
C = D - log_prior_orig  # constant
log_prior_new = np.log(0.1)  # prior for target breeds in reference training

print(f"sigma^2 = {sigma2:.4f}")
print(f"D = {D:.4f}")
print(f"C = {C:.4f}")
print(f"log_prior_new = {log_prior_new:.4f}")

def bias_from_weight(w, sigma2, C, prior):
    # w: weight vector (128,)
    # returns bias for multinomial logistic regression with shared isotropic covariance sigma2 I
    return -0.5 * sigma2 * np.sum(w**2) + np.log(prior) + C

# Build mapping
source_to_target = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t

# Candidate 1: average weights
new_w1 = np.zeros_like(fc2_w)
new_b1 = np.zeros_like(fc2_b)
for t in range(20):
    if t in source_to_target.values():
        # find the source that maps to this t
        s = [s for s, tgt in source_to_target.items() if tgt == t][0]
        w_avg = (fc2_w[t] + fc2_w[s]) / 2.0
        new_w1[t] = w_avg
        new_b1[t] = bias_from_weight(w_avg, sigma2, C, 0.1)
    else:
        # source breed: set to dummy
        new_w1[t] = 0.0
        new_b1[t] = -1000.0

# Candidate 2: sum weights
new_w2 = np.zeros_like(fc2_w)
new_b2 = np.zeros_like(fc2_b)
for t in range(20):
    if t in source_to_target.values():
        s = [s for s, tgt in source_to_target.items() if tgt == t][0]
        w_sum = fc2_w[t] + fc2_w[s]
        new_w2[t] = w_sum
        new_b2[t] = bias_from_weight(w_sum, sigma2, C, 0.1)
    else:
        new_w2[t] = 0.0
        new_b2[t] = -1000.0

# Candidate 3: keep target weights, just adjust bias
new_w3 = np.zeros_like(fc2_w)
new_b3 = np.zeros_like(fc2_b)
for t in range(20):
    if t in source_to_target.values():
        new_w3[t] = fc2_w[t]  # keep original target weight
        new_b3[t] = bias_from_weight(fc2_w[t], sigma2, C, 0.1)
    else:
        new_w3[t] = 0.0
        new_b3[t] = -1000.0

# Candidate 4: use only source weight for target
new_w4 = np.zeros_like(fc2_w)
new_b4 = np.zeros_like(fc2_b)
for t in range(20):
    if t in source_to_target.values():
        s = [s for s, tgt in source_to_target.items() if tgt == t][0]
        new_w4[t] = fc2_w[s]
        new_b4[t] = bias_from_weight(fc2_w[s], sigma2, C, 0.1)
    else:
        new_w4[t] = 0.0
        new_b4[t] = -1000.0

# Save all candidates
np.savez('/work/candidate_avg.npz', new_fc2_w=new_w1, new_fc2_b=new_b1)
np.savez('/work/candidate_sum.npz', new_fc2_w=new_w2, new_fc2_b=new_b2)
np.savez('/work/candidate_keep.npz', new_fc2_w=new_w3, new_fc2_b=new_b3)
np.savez('/work/candidate_src.npz', new_fc2_w=new_w4, new_fc2_b=new_b4)

print("Saved candidates: avg, sum, keep, src")
print("\nSample biases for target classes (avg):")
for t in sorted(source_to_target.values()):
    s = [s for s, tgt in source_to_target.items() if tgt == t][0]
    print(f"  {t} (from {s}): w_norm={np.linalg.norm(new_w1[t]):.4f}, bias={new_b1[t]:.4f}")
