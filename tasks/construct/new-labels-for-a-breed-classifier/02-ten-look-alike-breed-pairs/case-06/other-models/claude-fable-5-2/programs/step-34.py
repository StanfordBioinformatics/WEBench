# WHY: analyze EXECUTE results for candidate C3 (element-wise max): agreement with the source's merged decisions on the 64 scene probes and the gap between its logits and the true pair maximum (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C1 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C0 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C3 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
lse = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
mx = np.stack([np.maximum(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
absd = np.stack([np.abs(Zs[:, a] - Zs[:, b]) for a, b in pairs], 1)
d_lse = lse.argmax(1); d_max = mx.argmax(1); d0 = C0.argmax(1); d1 = C1.argmax(1); d3 = C3.argmax(1)
print("agreement with LSE-merge: C0 %.3f  C1 %.3f  C3 %.3f | with max-merge: C0 %.3f  C1 %.3f  C3 %.3f" % ((d0==d_lse).mean(), (d1==d_lse).mean(), (d3==d_lse).mean(), (d0==d_max).mean(), (d1==d_max).mean(), (d3==d_max).mean()))
print("%-11s %5s %5s %5s %5s %5s" % ("class", "LSE", "max", "C0", "C1", "C3"))
for c in range(10):
    print("%-11s %5d %5d %5d %5d %5d" % (cn[c], (d_lse==c).sum(), (d_max==c).sum(), (d0==c).sum(), (d1==c).sum(), (d3==c).sum()))
slack = C3 - mx
print("C3 logit minus true pair max: per-class mean:", slack.mean(0))
print("                               per-class std :", slack.std(0))
half = C3 - C0     # = half of sum_i |dw_i| h_i (+ bias diff): the term added to the pair mean
print("added term (C3 - C0): per-class mean:", half.mean(0), " std:", half.std(0))
print("|z_a - z_b|/2: per-class mean:", (absd/2).mean(0), " std:", (absd/2).std(0))
print("per-class corr(added term, |z_a-z_b|/2):", np.array([np.corrcoef(half[:, c], absd[:, c]/2)[0, 1] for c in range(10)]))
# does the slack vary mostly with the input (common to all classes) or by class?
sl_c = slack - slack.mean(1, keepdims=True)
print("slack: std of per-input mean %.2f ; std of class-relative part per class:" % slack.mean(1).std(), sl_c.std(0), " class-relative means:", sl_c.mean(0))
for i in [23, 26, 59, 3, 40, 48, 28, 39, 52]:
    print("probe %2d: LSE->%-10s C0->%-10s C1->%-10s C3->%-10s" % (i, cn[d_lse[i]], cn[d0[i]], cn[d1[i]], cn[d3[i]]))
