# WHY: Run CHECK on the simple average candidate saved at /work/answer.npz.
# This candidate uses new_w = (w_i + w_j)/2, new_b = (b_i + b_j)/2 + log(2).
# It is the first-order Taylor expansion of log-sum-exp around the point m where all original logits are equal.
import numpy as np

# Load the candidate to verify
ans = np.load('/work/answer.npz')
print("Shapes:", ans['new_fc2_w'].shape, ans['new_fc2_b'].shape)
print("Data types:", ans['new_fc2_w'].dtype, ans['new_fc2_b'].dtype)
print("Max abs values:", np.max(np.abs(ans['new_fc2_w'])), np.max(np.abs(ans['new_fc2_b'])))
# Check finiteness
assert np.all(np.isfinite(ans['new_fc2_w'])), "Non-finite in w"
assert np.all(np.isfinite(ans['new_fc2_b'])), "Non-finite in b"
print("All checks passed.")
