# WHY: Compute agreement for candidate_deblur2 on diverse_y_zero vs source on diverse_p.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p = pass8['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass12 = np.load('/work/pass_12.npz')
cand2_y0 = pass12['candidate_deblur2__outputs']
cls_cand2 = np.argmax(cand2_y0, axis=1)

print("Source on p classes:", cls_p)
print("Candidate deblur2 on y0 classes:", cls_cand2)
print("Agreement:", np.mean(cls_p == cls_cand2))
