# WHY: Tally hard-set agreement for the already-run candidate (pass 15 vs pass 14). Comparing already-built candidates is allowed.
import numpy as np
sa = np.argmax(np.load('/work/pass_14.npz')['source__outputs'],1)
out = np.load('/work/pass_15.npz')['cand2_l1.00_m__outputs']; ca = np.argmax(out,1)
d = np.where(sa!=ca)[0]
print('hard set: cand2_l1.00_m agreement %d/16, disagree %s' % (int((sa==ca).sum()), d.tolist()))
print('source argmax:', sa.tolist())
print('cand   argmax:', ca.tolist())
