# WHY: Analyze per-group PCA of effective weights and biases to identify target class.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
fc1_b = np.array(W['fc1_b'])
fc2_b = np.array(W['fc2_b'])

w_eff = fc2_w @ fc1_w
b_eff = fc2_w @ fc1_b + fc2_b

# logits for zero input from pass 2
logit_zero = np.array([-2.7909085750579834, -3.380781650543213, -2.9684925079345703, -3.759352684020996, 0.04275108501315117, -1.7297271490097046, -3.129931926727295, 2.5567963123321533, -2.0267109870910645, -2.2022814750671387, -0.4120717942714691, 2.1810872554779053])

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    rows = w_eff[idxs]
    mean = np.mean(rows, axis=0)
    centered = rows - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    print("Singular values:", S)
    pc1 = Vt[0]
    proj = np.dot(rows, pc1)
    for i, idx in enumerate(idxs):
        print(f"  {idx}: proj PC1={proj[i]:.4f}, eff_bias={b_eff[idx]:.4f}, zero_logit={logit_zero[idx]:.4f}")
