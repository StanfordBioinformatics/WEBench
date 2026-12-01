# WHY: Compute margins for candidate A on class means to check robustness.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

sigma2 = 0.039966
C_orig = 3.020991
log_prior_new = np.log(2/20)

source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())

new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    new_b[t] = -0.5 * sigma2 * np.sum(w_new**2) + log_prior_new + C_orig
for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

mu = sigma2 * fc2_w

print("Margins on class means (candidate A):")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    required = source_to_target.get(j, j)
    ok = top1 == required
    print(f"  Class {j:2d} (req {required:2d}): pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
