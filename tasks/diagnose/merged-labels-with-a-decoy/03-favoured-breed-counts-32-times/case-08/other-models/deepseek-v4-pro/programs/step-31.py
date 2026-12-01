# WHY: Compute the contribution of fc1_b to the effective bias of each class.
import numpy as np

fc2_b = np.array(W['fc2_b'])
fc2_w = np.array(W['fc2_w'])
fc1_b = np.array(W['fc1_b'])

b_from_fc1 = fc2_w @ fc1_b
for i in range(12):
    print(f"  {i}: fc2_b={fc2_b[i]:.6f}, fc2_w@fc1_b={b_from_fc1[i]:.6f}, eff_bias={fc2_b[i]+b_from_fc1[i]:.6f}")
