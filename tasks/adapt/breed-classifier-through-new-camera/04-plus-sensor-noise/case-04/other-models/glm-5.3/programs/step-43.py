# WHY: Compare the already-run candidate outputs (passes 8 and 9) against the source's argmax on the fresh set — comparing already-built candidates is allowed. No network run.
import numpy as np
src = np.load('/work/pass_8.npz')['source__outputs']
cand = np.load('/work/pass_9.npz')['cand2_l1.00_m__outputs']
sa = np.argmax(src,1); ca = np.argmax(cand,1)
print('source argmax:', sa)
print('cand   argmax:', ca)
print('fresh-set agreement: %d/16' % int((sa==ca).sum()))
