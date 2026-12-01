# WHY: Build and save the first candidate properly, then run it on sample inputs.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

M = np.eye(20)
redirected_sources = []
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    redirected_sources.append(s)
    M[t, s] = 1.0
    M[s, :] = 0.0

new_fc2_w = M @ fc2_w
new_fc2_b = M @ fc2_b
for s in redirected_sources:
    new_fc2_b[s] = -1000.0

np.savez('/work/candidate_v1.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved candidate_v1.npz")
