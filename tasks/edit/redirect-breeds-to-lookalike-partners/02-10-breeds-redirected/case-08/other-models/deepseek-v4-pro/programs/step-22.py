# WHY: Test the "average" strategy for all redirect pairs under Sigma=I.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

C_est = np.mean(fc2_b + 0.5 * np.sum(fc2_w**2, axis=1))
print("C_est:", C_est)

new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

for s, t in redirect:
    # New target weight: average of s and t
    new_w[t] = (fc2_w[t] + fc2_w[s]) / 2.0
    # New target bias: -0.5 * norm^2 + C_est
    new_b[t] = -0.5 * np.sum(new_w[t]**2) + C_est
    # Source: zero weight, very negative bias
    new_w[s] = 0.0
    new_b[s] = -10.0

# Compute expected logits under Sigma=I
E_new = new_w @ new_w.T + new_b[:, None]  # rows k, cols s (using new weights, but true means are still original? Wait: if we assume the true means are given by original w, then E[k|s] = w'_k^T w_s + b'_k. Because the true mu_s = w_s under Sigma=I.)
# Actually, under Sigma=I, the true mean of class s is w_s (since mu = Sigma w = w). So expected logit of class k given true class s is E[k|s] = w'_k^T w_s + b'_k.
E_new = new_w @ fc2_w.T + new_b[:, None]  # use original w_s for the true means

print("\nExpected predictions under new weights:")
mispredict = 0
for s in range(20):
    pred = np.argmax(E_new[:, s])
    true = s  # for source classes, the required unit is t, but here we check what the model predicts given the original mean of s. For source s, we want prediction = t.
    print(f"True class {s}: predicted {pred}, logits: {E_new[:, s]}")
    # For source classes, check if pred is the target
    if s in redirect[:,0]:
        t = redirect[redirect[:,0]==s][0,1]
        if pred != t:
            print(f"  ** FAIL: should be {t}")
            mispredict += 1
    else:
        # For target classes, pred should be s
        if pred != s:
            print(f"  ** FAIL: should be {s}")
            mispredict += 1

print(f"\nTotal mispredictions on expected logits: {mispredict}")
