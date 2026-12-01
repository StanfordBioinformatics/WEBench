# WHY: Compute agreement for candidate_color_only on synth_y_zero.
import numpy as np

pass3 = np.load('/work/pass_3.npz')
source_p = pass3['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass4 = np.load('/work/pass_4.npz')
cand_color = pass4['candidate_color_only__outputs']
cls_color = np.argmax(cand_color, axis=1)

print("Source on p classes:", cls_p)
print("Candidate color_only on y0 classes:", cls_color)
print("Agreement:", np.mean(cls_p == cls_color))
