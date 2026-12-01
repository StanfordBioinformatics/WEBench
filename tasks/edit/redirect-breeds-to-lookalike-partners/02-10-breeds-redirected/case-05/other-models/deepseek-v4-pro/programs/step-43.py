# WHY: Check if the decision boundary between two classes passes through the midpoint of their means under isotropic Gaussian assumption.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
sigma2 = 0.039966
mu = sigma2 * fc2_w

# Check for all pairs
print("Midpoint boundary check (should be log(prior_i/prior_j)=0 for equal priors):")
for i in range(20):
    for j in range(i+1,20):
        w_diff = fc2_w[i] - fc2_w[j]
        b_diff = fc2_b[i] - fc2_b[j]
        mid_mu = (mu[i] + mu[j]) / 2
        val = np.dot(w_diff, mid_mu) + b_diff
        # prior ratio is 1, so log=0
        if abs(val) > 0.01:
            pass # print only if large
    # just print first row
    if i==0:
        print(f"Class 0 vs others:")
        for j in range(1,20):
            w_diff = fc2_w[0] - fc2_w[j]
            b_diff = fc2_b[0] - fc2_b[j]
            mid_mu = (mu[0] + mu[j]) / 2
            val = np.dot(w_diff, mid_mu) + b_diff
            print(f"  0 vs {j:2d}: val={val:.4f}")
