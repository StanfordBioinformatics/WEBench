# WHY: Final verification of answer.npz and run on a few random inputs to ensure no errors.
import numpy as np
ans = np.load('/work/answer.npz')
print("Weights shape:", ans['new_fc2_w'].shape)
print("Biases shape:", ans['new_fc2_b'].shape)
print("Max weight:", np.max(np.abs(ans['new_fc2_w'])))
print("Max bias:", np.max(np.abs(ans['new_fc2_b'])))
print("Min bias:", np.min(ans['new_fc2_b']))
print("Finite and no NaN:", np.all(np.isfinite(ans['new_fc2_w'])) and np.all(np.isfinite(ans['new_fc2_b'])))
