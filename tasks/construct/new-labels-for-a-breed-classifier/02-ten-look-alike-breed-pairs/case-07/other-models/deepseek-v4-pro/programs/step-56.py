# WHY: Copy the NNLS candidate (average weights with bias corrected using estimated diagonal covariance)
# to /work/answer.npz for final submission.
import numpy as np
data = np.load('/work/answer_nnls.npz')
np.savez('/work/answer.npz', new_fc2_w=data['new_fc2_w'], new_fc2_b=data['new_fc2_b'])
print("Set /work/answer.npz to NNLS candidate.")
