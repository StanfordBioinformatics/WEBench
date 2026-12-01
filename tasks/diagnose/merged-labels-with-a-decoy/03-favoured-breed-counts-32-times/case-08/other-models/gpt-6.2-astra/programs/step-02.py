# WHY: Summarize head parameters by output row to look for one-sided adaptation and candidate merge destinations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
v=W['fc2_w']; b=W['fc2_b']; A=W['fc1_w']; a=W['fc1_b']
print("j, bias, mean, std, min q10 q25 q50 q75 q90 max, pos_fraction")
for j in range(len(v)):
    w=v[j]; print(j, b[j].round(4), w.mean().round(4), w.std().round(4), np.quantile(w,[0,.1,.25,.5,.75,.9,1]), (w>0).mean().round(4))
print("row correlations")
print(np.corrcoef(v))
print("fc1_w,fc1_b summaries", [np.quantile(u,[0,.1,.25,.5,.75,.9,1]) for u in (A,a)])
