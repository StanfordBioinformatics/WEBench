# WHY: Copy candidate 5 (fitted Sigma optimized gammas) to answer.npz, verify format, and do a final check.
import shutil
import numpy as np

shutil.copy('/work/cand5.npz', '/work/answer.npz')

# Verify
ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
print("new_fc2_w shape:", ans['new_fc2_w'].shape)
print("new_fc2_b shape:", ans['new_fc2_b'].shape)
# Check finite and bounds
assert np.all(np.isfinite(ans['new_fc2_w']))
assert np.all(np.isfinite(ans['new_fc2_b']))
assert np.max(np.abs(ans['new_fc2_w'])) <= 1e6
assert np.max(np.abs(ans['new_fc2_b'])) <= 1e6
print("All entries finite and within magnitude 1e6.")
print("Norms:", np.linalg.norm(ans['new_fc2_w'], axis=1))
print("Biases:", ans['new_fc2_b'])
