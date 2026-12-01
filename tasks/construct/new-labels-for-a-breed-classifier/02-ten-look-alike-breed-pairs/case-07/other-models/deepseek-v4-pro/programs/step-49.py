# WHY: Copy the NNLS candidate to /work/answer.npz for submission.
import numpy as np
data = np.load('/work/answer_nnls.npz')
np.savez('/work/answer.npz', new_fc2_w=data['new_fc2_w'], new_fc2_b=data['new_fc2_b'])
print("Copied NNLS candidate to /work/answer.npz")
