# WHY: Copy the best candidate (candidate_zopt) to /work/answer.npz and verify.
import numpy as np
import shutil

shutil.copy('/work/candidate_zopt.npz', '/work/answer.npz')
print("Copied candidate_zopt.npz to answer.npz")

ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
print("Shapes:", ans['new_fc2_w'].shape, ans['new_fc2_b'].shape)
print("Max abs weight:", np.max(np.abs(ans['new_fc2_w'])))
print("Max abs bias:", np.max(np.abs(ans['new_fc2_b'])))
print("Min bias:", np.min(ans['new_fc2_b']))
