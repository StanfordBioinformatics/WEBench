# WHY: Compute agreement for candidate_linear_map on diverse_y_zero vs source on diverse_p.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p = pass8['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass17 = np.load('/work/pass_17.npz')
cand_lm_y0 = pass17['candidate_linear_map__outputs']
cls_lm = np.argmax(cand_lm_y0, axis=1)

print("Source on p classes:", cls_p)
print("Candidate linear_map on y0 classes:", cls_lm)
print("Agreement:", np.mean(cls_p == cls_lm))
print("Number agree:", np.sum(cls_p == cls_lm))
