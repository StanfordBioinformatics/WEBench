# WHY: Tally agreement of all already-run candidates on the fresh set (pass 8 source vs passes 9-13). Comparing already-built candidates is allowed.
import numpy as np
src = np.load('/work/pass_8.npz')['source__outputs']; sa = np.argmax(src,1)
runs = [('cand2_l1.00_m','pass_9'), ('cand2_l1.00_v','pass_10'), ('cand3_r3','pass_11'), ('cand4_var','pass_12'), ('cand4_alpha','pass_13')]
for name, pf in runs:
    out = np.load('/work/%s.npz'%pf)[name+'__outputs']; ca = np.argmax(out,1)
    d = np.where(sa!=ca)[0]
    print('%-14s agreement %d/16  disagree %s' % (name, int((sa==ca).sum()), d.tolist()))
