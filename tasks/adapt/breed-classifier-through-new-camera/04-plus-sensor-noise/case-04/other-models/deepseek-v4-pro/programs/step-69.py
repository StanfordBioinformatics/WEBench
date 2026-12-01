# WHY: Compute agreement for candidate_opt_linear2 on diverse_y_zero.
import numpy as np

pass8 = np.load('/work/pass_8.npz')['source__outputs']
cls_p = np.argmax(pass8, axis=1)

pass21 = np.load('/work/pass_21.npz')['candidate_opt_linear2__outputs']
cls_opt = np.argmax(pass21, axis=1)

print("Source on p:", cls_p)
print("Opt_linear2 on y0:", cls_opt)
print("Agreement:", np.mean(cls_p == cls_opt))
