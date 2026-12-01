# WHY: Copy candidate 5 (the one with optimized gammas under fitted Sigma) to answer.npz and verify.
import shutil
import numpy as np

# Copy
shutil.copy('/work/cand5.npz', '/work/answer.npz')

# Load and print summary
ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
print("new_fc2_w shape:", ans['new_fc2_w'].shape)
print("new_fc2_b shape:", ans['new_fc2_b'].shape)
print("new_fc2_w norms:", np.linalg.norm(ans['new_fc2_w'], axis=1))
print("new_fc2_b:", ans['new_fc2_b'])
