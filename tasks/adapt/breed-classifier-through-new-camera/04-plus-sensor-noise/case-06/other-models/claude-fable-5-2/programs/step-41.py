# WHY: write the remaining members of the stated canonical-mode family: M2d (n_eff=2) and M1d (n_eff=1 = MMSE), both with conditional gamma linearisation and mean-preserving bias shift
import numpy as np, sys
sys.path.insert(0,'/work')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin_s = L.linearise2(W, mdl); cn = L.canon(mdl)
for n_eff, tag in [(2.0, 'M2d'), (1.0, 'M1d')]:
    q = L.q_modes(W, mdl, n_eff, cn); d = L.finish(W, mdl, q, lin_s, delta_k=1.0)
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=d['w'], conv1_b=d['b'])
    sz2 = d['sig_z']**2
    print(tag, "coherent gain", d['g']); print(tag, "noise/sig2", d['v_noise']/sz2); print(tag, "delta", d['delta'], "max|w|", np.abs(d['w']).max())
