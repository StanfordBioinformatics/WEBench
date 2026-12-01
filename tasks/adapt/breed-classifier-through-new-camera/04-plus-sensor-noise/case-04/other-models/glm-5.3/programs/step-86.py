# WHY: Tally cand9_tau115 vs cand8_avg on the fresh set (pass 26 vs pass 19 vs pass 8). Comparing already-built candidates is allowed.
import numpy as np
sa = np.argmax(np.load('/work/pass_8.npz')['source__outputs'],1)
for nm, pf in [('cand8_avg','pass_19'), ('cand9_tau115','pass_26')]:
    ca = np.argmax(np.load('/work/%s.npz'%pf)['%s__outputs'%nm],1)
    print('%-14s fresh set: %d/16, disagree %s' % (nm, int((sa==ca).sum()), np.where(sa!=ca)[0].tolist()))
