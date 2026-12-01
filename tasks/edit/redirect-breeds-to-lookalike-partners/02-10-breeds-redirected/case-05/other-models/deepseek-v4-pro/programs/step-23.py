# WHY: Evaluate candidate_v1 (sum of logits) on the class means to see if it works.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

# Build candidate_v1 weights
M = np.eye(20)
redirected_sources = []
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    redirected_sources.append(s)
    M[t, s] = 1.0
    M[s, :] = 0.0

new_w = M @ fc2_w
new_b = M @ fc2_b
for s in redirected_sources:
    new_b[s] = -1000.0

# Class means (using sigma2 estimated earlier)
sigma2 = 0.039966
mu = sigma2 * fc2_w  # (20,128)

print("Evaluation of candidate_v1 on class means:")
source_to_target = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t

for j in range(20):
    h = mu[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} -> pred {pred:2d} {status}")
