# WHY: build the converged band-equalised design (B) as a no-gamma diagnostic candidate and as a full-camera candidate with the Weber-weighted linearisation (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
muz = K @ np.repeat(Mf['mp'], 15) + b; varz = L3.var_(K, Mf['Rpp'])
KtB = np.load('/work/Kt_B.npy')
be = L3.band_energy(pr, Mf, KtB)
print("design B band power ratios:", [round(float(x[1].sum()/x[0].sum()), 3) for x in be], " noise sd mean %.3f" % np.sqrt(L3.var_(KtB, Mf['Dn'])).mean())
L.save_candidate('/work/t_B_lin.npz', KtB, muz - KtB @ np.repeat(Mf['mv'], 15))
De = dict(Kt=KtB, theta=np.zeros(32), muz=muz, varz=varz, K=K)
a1, b1 = L3.linearize(Mf, De, cond=True, own=True)
aw, bw = L3.linearize_w(Mf, De, cond=True, power=2.0, own=True)
Kp, bp = L3.assemble2(Mf, De, a1, b1, aw, bw)
L.save_candidate('/work/f_B_weber.npz', Kp, bp)
print("f_B_weber saved; |Kp| mean %.2f max %.2f; bias" % (np.linalg.norm(Kp, axis=1).mean(), np.linalg.norm(Kp, axis=1).max()), bp)
