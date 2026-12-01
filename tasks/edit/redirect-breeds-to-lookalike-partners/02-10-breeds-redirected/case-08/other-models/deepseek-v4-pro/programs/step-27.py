# WHY: Compute expected logits for the "average + log2" candidate, check margins and potential failures.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
log2 = np.log(2.0)

new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

for s, t in redirect:
    w_avg = (fc2_w[t] + fc2_w[s]) / 2.0
    diff = fc2_w[t] - fc2_w[s]
    norm2_diff = np.sum(diff**2)
    b_t_new = (fc2_b[t] + fc2_b[s]) / 2.0 + 0.125 * norm2_diff + log2
    new_w[t] = w_avg
    new_b[t] = b_t_new
    new_w[s] = 0.0
    new_b[s] = -10.0

# Expected logits under new weights, assuming true means are original w_j (since Sigma=I)
E_new = new_w @ fc2_w.T + new_b[:, None]  # (20,20)

print("Margins per true class (new weights):")
margins = []
for j in range(n):
    # Determine required class
    if j in redirect[:,0]:
        idx = np.where(redirect[:,0] == j)[0][0]
        req = redirect[idx, 1]
    else:
        req = j
    correct = E_new[req, j]
    temp = E_new[:, j].copy()
    temp[req] = -np.inf
    max_other = np.max(temp)
    margin = correct - max_other
    margins.append(margin)
    pred = np.argmax(E_new[:, j])
    if pred != req:
        status = "FAIL"
    else:
        status = "ok"
    print(f"  True {j:2d} -> req {req:2d}: pred {pred:2d}, margin {margin:+.4f} {status}")

print("\nMin margin:", min(margins))
# Count failures
failures = sum(1 for j in range(n) if np.argmax(E_new[:, j]) != (redirect[redirect[:,0]==j][0,1] if j in redirect[:,0] else j))
print("Number of mispredictions:", failures)

# Check the C0 for preserved classes (not sources, not targets? Actually targets are modified, sources suppressed)
# We care about classes that are neither source nor target: they are unmodified.
untouched = [k for k in range(n) if k not in redirect[:,0] and k not in redirect[:,1]]
print("Untouched classes:", untouched)
for k in untouched:
    # Their expected logit for themselves
    own = E_new[k, k]
    # Best other
    temp = E_new[:, k].copy()
    temp[k] = -np.inf
    best_other = np.argmax(temp)
    margin_own = own - temp[best_other]
    print(f"  Untouched {k}: own {own:.4f}, best other {best_other} {temp[best_other]:.4f}, margin {margin_own:.4f}")
