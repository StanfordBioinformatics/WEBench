# WHY: Build and compare several candidate designs on class means and on sample inputs (using fc1 from source).
# We'll also compute the logits on class means to ensure no degeneracy.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

# Estimate sigma2 from regression of b on -0.5||w||^2
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
sigma2 = coeff[0]
C_plus_log_prior = coeff[1]
log_prior_orig = np.log(1/20)
C_orig = C_plus_log_prior - log_prior_orig
print(f"sigma2 = {sigma2:.6f}, C_orig = {C_orig:.6f}")

# Build mappings
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())

# Candidate A: LDA with fitted isotropic model (average weights, bias from model)
new_w_A = np.zeros_like(fc2_w)
new_b_A = np.zeros(20)
log_prior_new = np.log(2/20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w_A[t] = w_new
    new_b_A[t] = -0.5 * sigma2 * np.sum(w_new**2) + log_prior_new + C_orig
for s in sources:
    new_w_A[s] = 0.0
    new_b_A[s] = -1000.0

# Candidate B: average weights, bias from averaging original biases + correction
new_w_B = np.zeros_like(fc2_w)
new_b_B = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w_B[t] = w_new
    # b_new = (b_t + b_s)/2 + sigma2 * 0.125 * ||w_t - w_s||^2 + log(2)
    b_avg = (fc2_b[t] + fc2_b[s]) / 2.0
    diff_norm_sq = np.sum((fc2_w[t] - fc2_w[s])**2)
    new_b_B[t] = b_avg + sigma2 * 0.125 * diff_norm_sq + np.log(2)
for s in sources:
    new_w_B[s] = 0.0
    new_b_B[s] = -1000.0

# Candidate C: keep target weights unchanged, adjust bias for merged prior?
# Actually, for target classes, keep original w_t, but adjust bias to account for the fact that the class now includes source data?
# Under LDA, if we keep w_t but the true mean is mu_avg, the optimal bias would be different.
# This is likely worse, but let's test.
new_w_C = np.zeros_like(fc2_w)
new_b_C = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    new_w_C[t] = fc2_w[t]  # keep original target weight
    # What should bias be? If we keep w_t, the effective mean is mu_t = sigma2 w_t, but the data includes mu_s.
    # The optimal bias for a fixed weight w_t on data with mean mu_avg is?
    # Not straightforward. Let's just set bias to original b_t + log(2) to increase prior.
    new_b_C[t] = fc2_b[t] + np.log(2)
for s in sources:
    new_w_C[s] = 0.0
    new_b_C[s] = -1000.0

# Evaluate on class means (using mu = sigma2 * w_orig)
mu = sigma2 * fc2_w
print("\nEvaluation on class means:")
def eval_candidate(new_w, new_b, name):
    print(f"\n{name}:")
    errors = 0
    for j in range(20):
        h = mu[j]
        logits = new_w @ h + new_b
        pred = np.argmax(logits)
        required = source_to_target.get(j, j)
        ok = pred == required
        if not ok: errors += 1
        print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {'OK' if ok else 'FAIL'}")
    print(f"  Errors: {errors}/20")

eval_candidate(new_w_A, new_b_A, "Candidate A (LDA isotropic)")
eval_candidate(new_w_B, new_b_B, "Candidate B (avg bias + corr)")
eval_candidate(new_w_C, new_b_C, "Candidate C (keep w_t, b_t+log2)")

# Save Candidate A and B
np.savez('/work/candidate_A.npz', new_fc2_w=new_w_A, new_fc2_b=new_b_A)
np.savez('/work/candidate_B.npz', new_fc2_w=new_w_B, new_fc2_b=new_b_B)
print("\nSaved candidates A and B.")
