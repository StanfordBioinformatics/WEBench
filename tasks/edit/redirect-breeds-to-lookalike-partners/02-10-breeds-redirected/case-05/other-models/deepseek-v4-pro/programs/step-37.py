# WHY: Compute margins for candidate_sum on class means.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

cand = np.load('/work/candidate_sum.npz')
new_w = cand['new_fc2_w']
new_b = cand['new_fc2_b']

sigma2 = 0.04
mu = sigma2 * fc2_w

source_to_target = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t

print("Candidate_sum margins on class means:")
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
