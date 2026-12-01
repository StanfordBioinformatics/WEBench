# WHY: weights-only quantities that should govern the excess of the unit-wise max over the true pair max: one-sided L1 masses of the pair differences; compare (analysis only) with the excess measured on probes and with the same masses weighted by the measured mean fc1 activation
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Hh = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__fc1'] for p in range(2, 8)], 0)     # 96 probes
hbar = Hh.mean(0)
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C3 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
mx = np.stack([np.maximum(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
slack = (C3 - mx).mean(0)
print("fc2 weight skew: mean %.4f, mean of positives %.4f (n=%d), mean of negatives %.4f (n=%d)" % (W2.mean(), W2[W2 > 0].mean(), (W2 > 0).sum(), W2[W2 < 0].mean(), (W2 < 0).sum()))
print("measured mean fc1 activation: mean %.3f, min %.3f, max %.3f; units with mean<0.01: %d" % (hbar.mean(), hbar.min(), hbar.max(), (hbar < 0.01).sum()))
rows = []
for c, (a, b) in enumerate(pairs):
    d = W2[a] - W2[b]
    Lp, Ln = d[d > 0].sum(), -d[d < 0].sum()
    Pp, Pn = (d[d > 0]*hbar[d > 0]).sum(), -(d[d < 0]*hbar[d < 0]).sum()
    rows.append((Lp, Ln, min(Lp, Ln), Pp, Pn, min(Pp, Pn)))
    print("%-11s L1+ %.2f L1- %.2f min %.2f | activation-weighted: P %.2f N %.2f min %.2f | measured mean excess %.2f" % (cn[c], Lp, Ln, min(Lp, Ln), Pp, Pn, min(Pp, Pn), slack[c]))
R = np.array(rows)
print("corr(measured excess, min(L1+,L1-)) = %.2f ; corr(measured excess, activation-weighted min) = %.2f ; corr(measured excess, total L1/2) = %.2f" % (np.corrcoef(slack, R[:, 2])[0, 1], np.corrcoef(slack, R[:, 5])[0, 1], np.corrcoef(slack, (R[:, 0] + R[:, 1])/2)[0, 1]))
print("ratio measured excess / activation-weighted min:", slack/R[:, 5])
print("ratio measured excess / (min(L1+,L1-) * mean activation):", slack/(R[:, 2]*hbar.mean()))
