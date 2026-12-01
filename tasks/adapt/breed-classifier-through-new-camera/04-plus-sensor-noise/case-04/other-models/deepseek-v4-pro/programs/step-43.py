# WHY: Compute agreement of source on diverse_y_zero vs diverse_p, and candidate_deblur2 on diverse_y_zero vs diverse_p.
import numpy as np

# Load results
pass8 = np.load('/work/pass_8.npz')
source_p = pass8['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass11 = np.load('/work/pass_11.npz')
source_y0 = pass11['source__outputs']
cls_src_y0 = np.argmax(source_y0, axis=1)

print("Source on p (diverse):", cls_p)
print("Source on y_zero:", cls_src_y0)
print("Source agreement (y_zero vs p):", np.mean(cls_p == cls_src_y0))

# Load candidate_deblur2 on diverse_y_zero? We haven't run that. Let's run in next pass.
