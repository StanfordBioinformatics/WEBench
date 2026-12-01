# WHY: Final verification of the saved answer and ensure it meets all constraints.
import numpy as np

ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
print("new_fc2_w: shape", ans['new_fc2_w'].shape, "dtype", ans['new_fc2_w'].dtype)
print("new_fc2_b: shape", ans['new_fc2_b'].shape, "dtype", ans['new_fc2_b'].dtype)
print("W min/max:", ans['new_fc2_w'].min(), ans['new_fc2_w'].max())
print("b min/max:", ans['new_fc2_b'].min(), ans['new_fc2_b'].max())
print("Any NaN?", np.any(np.isnan(ans['new_fc2_w'])), np.any(np.isnan(ans['new_fc2_b'])))
print("Any Inf?", np.any(np.isinf(ans['new_fc2_w'])), np.any(np.isinf(ans['new_fc2_b'])))
