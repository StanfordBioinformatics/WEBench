# WHY: Evaluate candidate_sum on class means to see margins.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

# Load candidate_sum
cand = np.load('/work/candidate_sum.npz')
new_w = cand['new_fc2_w']
new_b = cand['new_fc2_b']

# Class means using isotropic sigma2=0.04
sigma2 = 0.04
mu = sigma2 * fc2_w

source_to_target = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t

print("Candidate_sum evaluation on class means:")
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    ok = pred == required
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {'OK' if ok else 'FAIL'}")
