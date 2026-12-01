# WHY: Compute argmax classes for candidate_deblur2 on synth_y_zero and compare to source on p.
import numpy as np

pass3 = np.load('/work/pass_3.npz')
source_p = pass3['source__outputs']
cls_p = np.argmax(source_p, axis=1)

pass6 = np.load('/work/pass_6.npz')
cand2_y0 = pass6['candidate_deblur2__outputs']
cls_cand2 = np.argmax(cand2_y0, axis=1)

print("Source on p classes:", cls_p)
print("Candidate deblur2 on y0 classes:", cls_cand2)
print("Agreement:", np.mean(cls_p == cls_cand2))

# Also compute source on y0 classes
pass5 = np.load('/work/pass_5.npz')
source_y0 = pass5['source__outputs']
cls_src_y0 = np.argmax(source_y0, axis=1)
print("Source on y0 classes:", cls_src_y0)
print("Source agreement:", np.mean(cls_p == cls_src_y0))
