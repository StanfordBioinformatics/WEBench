# WHY: Compute agreement for candidate_bias_correct on diverse_y_zero vs source on diverse_p.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p = pass8['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass14 = np.load('/work/pass_14.npz')
cand_bc_y0 = pass14['candidate_bias_correct__outputs']
cls_bc = np.argmax(cand_bc_y0, axis=1)

print("Source on p classes:", cls_p)
print("Candidate bias_correct on y0 classes:", cls_bc)
print("Agreement:", np.mean(cls_p == cls_bc))
