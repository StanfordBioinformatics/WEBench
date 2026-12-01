# WHY: Build candidate_D using average weights and bias formula derived from LDA, then evaluate on proxy means.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

# Estimate sigma2 from regression without v
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
sigma2 = coeff[0]
print(f"Estimated sigma2 = {sigma2:.6f}")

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

# New weights and biases
new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)

for t in targets:
    s = target_to_source[t]
    w_t = fc2_w[t]
    w_s = fc2_w[s]
    b_t = fc2_b[t]
    b_s = fc2_b[s]
    w_new = (w_t + w_s) / 2.0
    diff_norm_sq = np.sum((w_t - w_s)**2)
    b_new = (b_t + b_s) / 2.0 + sigma2 * 0.125 * diff_norm_sq + np.log(2)
    new_w[t] = w_new
    new_b[t] = b_new
    print(f"  Target {t:2d} (source {s:2d}): b_avg={(b_t+b_s)/2:.4f}, corr={sigma2*0.125*diff_norm_sq:.6f}, log2={np.log(2):.4f}, b_new={b_new:.4f}")

for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

# Evaluate on proxy means (assuming v=0, mu = sigma2 * w)
mu = sigma2 * fc2_w
print("\nEvaluation on proxy means (v=0):")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

# Margins
print("\nMargins on proxy means:")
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
    if margin < min_margin:
        min_margin = margin
    print(f"  Class {j:2d}: pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
print(f"Minimum margin: {min_margin:.6f}")

# Save candidate
np.savez('/work/candidate_D.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate_D.npz")
