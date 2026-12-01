# WHY: Assemble the second batch of measured hidden activations and redo the stratum analysis with 7 (group A) and 6 (group B) source-like probes: target-row excess over the three restored source rows as a function of the fraction of the group's source probes that activate each unit. Also record how each probe's activity is distributed over these strata. No network is run here.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
H1 = np.load('/work/H_support.npy')
H2 = np.zeros((8, 128))
for i in range(11):
    pn = 23 + i//2
    d = np.load('/work/pass_%d.npz' % pn, allow_pickle=True); arr = np.array(d['RU%d__outputs' % i])
    for j in range(12):
        k = 12*i + j
        if k < 128: H2[:, k] = arr[:, j]
np.save('/work/H_support2.npy', H2)
print("S second batch:", H2.sum(1), "active counts:", (H2 > 0.05).sum(1))
eps = 0.05
HA = np.vstack([H1[0:3], H2[0:4]]); HB = np.vstack([H1[3:6], H2[4:7]])
aA = (HA > eps).mean(0); aB = (HB > eps).mean(0)
np.savez('/work/support_fracs.npz', aA=aA, aB=aB)
bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']; una = [0,1,4,7]
bins = [(-1, 0.0), (0.0, 0.34), (0.34, 0.67), (0.67, 1.0)]
for g, t, srcs, a in (('A', 3, [2,8,10], aA), ('B', 6, [5,9,11], aB)):
    print("group %s: distribution of activation fraction: n(a=0)=%d, n(0<a<=1/3)=%d, n(1/3<a<=2/3)=%d, n(a>2/3)=%d, n(a=1)=%d" % (g, (a == 0).sum(), ((a > 0) & (a <= 0.34)).sum(), ((a > 0.34) & (a <= 0.67)).sum(), (a > 0.67).sum(), (a == 1).sum()))
    for lo, hi in bins:
        m = (a > lo) & (a <= hi)
        if m.sum() == 0: continue
        ms = np.mean([W2n[c, m].mean() for c in srcs])
        print("   a in (%.2f, %.2f]: n=%3d  target %.4f  sources mean %.4f (each %s)  excess %.4f  unaffected %.4f" % (lo, hi, m.sum(), fc2_w[t, m].mean(), ms, np.round([W2n[c, m].mean() for c in srcs], 3), fc2_w[t, m].mean() - ms, fc2_w[una][:, m].mean()))
    # regression of (target - mean sources) on a (weights vs measured fraction; descriptive)
    y = fc2_w[t] - W2n[srcs].mean(0); A_ = np.vstack([np.ones(128), a]).T
    coef, *_ = np.linalg.lstsq(A_, y, rcond=None); print("   descriptive line: excess ~ %.4f + %.4f * a ; corr %.3f" % (coef[0], coef[1], np.corrcoef(a, y)[0,1]))
labs1 = ['Bom','RBl','Sph','Pyr','Sam','Whe','Hav_bw','Hav_cream']; labs2 = ['Bom_dark','Bom_grass','RBl_wood','Sph_grey','Pyr_patch','Sam_indoor','Whe_indoor','Aby']
print("activity-weighted mean of aA and aB for each measured probe:")
for labs, Hx in ((labs1, H1), (labs2, H2)):
    for i, l in enumerate(labs):
        w = Hx[i]/Hx[i].sum(); print("   %-11s S=%6.1f  <aA>=%.2f  <aB>=%.2f  share of activity on units with aB=0: %.2f, aA=0: %.2f" % (l, Hx[i].sum(), w@aA, w@aB, w[aB == 0].sum(), w[aA == 0].sum()))
