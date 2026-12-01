# WHY: Final sanity check: ensure the answer file is correct and ready.
import numpy as np
data = np.load('/work/answer.npz')
print("W shape:", data['new_fc2_w'].shape)
print("b shape:", data['new_fc2_b'].shape)
print("W min/max:", data['new_fc2_w'].min(), data['new_fc2_w'].max())
print("b min/max:", data['new_fc2_b'].min(), data['new_fc2_b'].max())
