# WHY: Compute sum of effective weights per group and norms.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
b_eff = np.array(W['fc2_b']) + fc2_w @ W['fc1_b']

for name, idxs in groups.items():
    s = np.sum(w_eff[idxs], axis=0)
    print(f"Group {name} sum norm: {np.linalg.norm(s):.4f}")
    sb = np.sum(b_eff[idxs])
    print(f"Group {name} sum eff bias: {sb:.4f}")
    for i in idxs:
        print(f"  {i}: eff_bias={b_eff[i]:.4f}, norm={np.linalg.norm(w_eff[i]):.4f}")

total_sum = np.sum(w_eff, axis=0)
print(f"Total sum norm: {np.linalg.norm(total_sum):.4f}")
print(f"Total sum eff bias: {np.sum(b_eff):.4f}")
