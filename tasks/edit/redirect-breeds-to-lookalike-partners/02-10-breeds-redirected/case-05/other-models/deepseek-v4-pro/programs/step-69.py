# WHY: Perform a final check on the answer weights: verify that the required mapping is correct on the proxy means, and compute the maximum absolute value.
import numpy as np

ans = np.load('/work/answer.npz')
new_w = ans['new_fc2_w']
new_b = ans['new_fc2_b']

print("Max abs weight:", np.max(np.abs(new_w)))
print("Max abs bias:", np.max(np.abs(new_b)))
print("Min bias:", np.min(new_b))

# Check proxy means again
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

sigma2 = 0.039966
mu = sigma2 * fc2_w

source_to_target = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t

errors = 0
for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    if pred != required:
        errors += 1
        print(f"ERROR: class {j} req {required} got {pred}")
if errors == 0:
    print("All 20 proxy means correctly classified.")
else:
    print(f"Errors: {errors}")
