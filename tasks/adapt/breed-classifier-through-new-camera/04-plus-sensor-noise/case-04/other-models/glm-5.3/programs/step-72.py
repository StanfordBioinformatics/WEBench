# WHY: Tally cand8_avg on the fresh set (pass 19 vs pass 8). Comparing already-built candidates is allowed.
import numpy as np
sa = np.argmax(np.load('/work/pass_8.npz')['source__outputs'],1)
out = np.load('/work/pass_19.npz')['cand8_avg__outputs']; ca = np.argmax(out,1)
print('fresh set: cand8_avg agreement %d/16, disagree %s' % (int((sa==ca).sum()), np.where(sa!=ca)[0].tolist()))
