# WHY: Weights + measured supports: check whether the target rows' structure WITHIN the source-active (core) units is compressed relative to healthy-like rows (standard deviation within strata, and row norms), to decide whether a uniform un-boost on those units is the right form. No network is run.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sf = np.load('/work/support_fracs.npz'); aA = sf['aA']; aB = sf['aB']
bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']; Fp = np.load('/work/F_parts.npz'); WF = Fp['WF']
for nm, a in (('A', aA), ('B', aB)):
    core = a > 0.67; zero = a == 0; mid = ~core & ~zero
    print("group %s strata: core n=%d, mid n=%d, zero n=%d" % (nm, core.sum(), mid.sum(), zero.sum()))
    print("   row: std within core | mean core | std within zero | mean zero   (rows: suppressed restored, others as given; then final target rows)")
    for c in range(12):
        r = W2n[c]
        print("   %s  %.4f | %+.4f | %.4f | %+.4f" % (names[c], r[core].std(), r[core].mean(), r[zero].std(), r[zero].mean()))
    t = 3 if nm == 'A' else 6
    print("   final %s  %.4f | %+.4f | %.4f | %+.4f" % (names[t], WF[t][core].std(), WF[t][core].mean(), WF[t][zero].std(), WF[t][zero].mean()))
# correlation of target row with each source row within the group's core units (given target, restored sources), vs correlations among unaffected rows on the same units
for nm, a, t, srcs in (('A', aA, 3, [2,8,10]), ('B', aB, 6, [5,9,11])):
    core = a > 0.67
    print("group %s core units: corr(target given, source restored):" % nm, [round(np.corrcoef(fc2_w[t, core], W2n[c, core])[0,1], 3) for c in srcs], " corr between sources:", [round(np.corrcoef(W2n[srcs[i], core], W2n[srcs[j], core])[0,1], 3) for i in range(3) for j in range(i+1, 3)], " corr among unaffected:", [round(np.corrcoef(fc2_w[i, core], fc2_w[j, core])[0,1], 3) for i in (0,1,4,7) for j in (0,1,4,7) if i < j])
print("std of full rows (given):", np.round(fc2_w.std(1), 4))
print("std of full rows (final):", np.round(WF.std(1), 4))
