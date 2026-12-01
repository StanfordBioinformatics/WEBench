# WHY: Compute agreement for candidate_linear_map on diverse_y_noisy vs source on diverse_p.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p = pass8['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass18 = np.load('/work/pass_18.npz')
cand_lm_yn = pass18['candidate_linear_map__outputs']
cls_lm = np.argmax(cand_lm_yn, axis=1)

print("Source on p classes:", cls_p)
print("Candidate linear_map on y_noisy classes:", cls_lm)
print("Agreement:", np.mean(cls_p == cls_lm))
print("Number agree:", np.sum(cls_p == cls_lm))
