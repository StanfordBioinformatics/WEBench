# WHY: Compute original fc2 margins on class means to compare with candidate A.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

sigma2 = 0.039966
mu = sigma2 * fc2_w

print("Original margins on class means:")
for j in range(20):
    h = mu[j]
    logits = fc2_w @ h + fc2_b
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    ok = top1 == j
    print(f"  Class {j:2d}: pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
