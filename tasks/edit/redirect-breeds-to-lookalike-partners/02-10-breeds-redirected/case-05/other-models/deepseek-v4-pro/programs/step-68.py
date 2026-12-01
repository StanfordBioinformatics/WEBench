# WHY: Estimate the accuracy of the candidate on the class means by computing the margin in units of standard deviation of the logit difference.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w']
sigma2 = 0.039966

ans = np.load('/work/answer.npz')
new_w = ans['new_fc2_w']
new_b = ans['new_fc2_b']

# For each class j, the required target is y_j. The logit difference between y_j and any other class k is:
# d = (w_{y_j} - w_k)^T h + (b_{y_j} - b_k). For h ~ N(mu_j, sigma2 I), the variance of d is sigma2 * ||w_{y_j} - w_k||^2.
# The mean is margin = (w_{y_j} - w_k)^T mu_j + (b_{y_j} - b_k).
# We'll compute for each j the worst-case k (lowest margin) and the corresponding z-score.

mu = sigma2 * fc2_w  # class means

source_to_target = {}
redirect = W['redirect']
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t

print("Worst-case z-scores for each class (lower z means higher misclassification probability):")
worst_z = np.inf
for j in range(20):
    y = source_to_target.get(j, j)
    w_y = new_w[y]
    b_y = new_b[y]
    min_z = np.inf
    worst_k = -1
    for k in range(20):
        if k == y or new_b[k] < -999:  # source classes have -1000 bias, ignore them as competitors
            continue
        w_k = new_w[k]
        b_k = new_b[k]
        diff_w = w_y - w_k
        diff_b = b_y - b_k
        mean_diff = np.dot(diff_w, mu[j]) + diff_b
        std_diff = np.sqrt(sigma2 * np.sum(diff_w**2))
        if std_diff > 0:
            z = mean_diff / std_diff
        else:
            z = np.inf
        if z < min_z:
            min_z = z
            worst_k = k
    prob_error = norm.cdf(-min_z) if min_z < 10 else 0.0
    if min_z < worst_z:
        worst_z = min_z
    print(f"  Class {j:2d} (req {y:2d}): worst competitor {worst_k:2d}, margin_mean={mean_diff:.4f}, std={std_diff:.4f}, z={min_z:.4f}, p_error={prob_error:.6f}")

print(f"\nWorst-case z-score across all classes: {worst_z:.4f}")
