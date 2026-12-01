# WHY: Copy the bias_opt candidate to answer.npz for submission.
import numpy as np
import shutil
shutil.copy('/work/answer_bias_opt.npz', '/work/answer.npz')
print("Copied bias_opt to answer.npz")
# Verify
data = np.load('/work/answer.npz')
print("new_fc2_w shape:", data['new_fc2_w'].shape)
print("new_fc2_b shape:", data['new_fc2_b'].shape)
print("Finite:", np.all(np.isfinite(data['new_fc2_w'])), np.all(np.isfinite(data['new_fc2_b'])))
print("Max abs:", np.max(np.abs(data['new_fc2_w'])), np.max(np.abs(data['new_fc2_b'])))
