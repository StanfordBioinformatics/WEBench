# WHY: Tally hard-set agreement for cand6_mix (pass 16 vs pass 14). Comparing already-built candidates is allowed.
import numpy as np
sa = np.argmax(np.load('/work/pass_14.npz')['source__outputs'],1)
out = np.load('/work/pass_16.npz')['cand6_mix__outputs']; ca = np.argmax(out,1)
print('hard set: cand6_mix agreement %d/16, disagree %s' % (int((sa==ca).sum()), np.where(sa!=ca)[0].tolist()))
print('source argmax:', sa.tolist())
print('cand   argmax:', ca.tolist())
