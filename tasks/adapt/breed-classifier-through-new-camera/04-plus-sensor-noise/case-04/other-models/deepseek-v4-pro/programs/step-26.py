# WHY: Compute agreement for candidate_deblur2 on simple test images (y_batch) vs source on p_batch.
import numpy as np

pass1 = np.load('/work/pass_1.npz')
source_p = pass1['source__outputs']  # 6,12
cls_p = np.argmax(source_p, axis=1)

pass7 = np.load('/work/pass_7.npz')
cand2_y = pass7['candidate_deblur2__outputs']  # 6,12
cls_cand2 = np.argmax(cand2_y, axis=1)

print("Simple test - Source on p:", cls_p)
print("Simple test - Candidate deblur2 on y0:", cls_cand2)
print("Agreement:", np.mean(cls_p == cls_cand2))
