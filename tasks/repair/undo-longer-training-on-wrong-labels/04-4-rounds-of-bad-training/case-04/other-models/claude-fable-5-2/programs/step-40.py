# WHY: Weights + measured supports: compare, within each group, the target row with the three restored source rows on unit strata defined by how many of the group's three source-like probes activate the unit (0..3). Under the stated mechanism (Adam boosted the target row on units active on source photos), the target's excess over its sources on the source-active strata estimates the boost per unit.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
H = np.load('/work/H_support.npy'); bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']   # suppressed rows restored (common e-shift + pattern removal), others as given
eps = 0.05; una = [0,1,4,7]
for g, t, srcs, idx in (('A', 3, [2,8,10], [0,1,2]), ('B', 6, [5,9,11], [3,4,5])):
    cnt = (H[idx] > eps).sum(0)
    other = [5,9,11,6] if g == 'A' else [2,8,10,3]
    print("group %s: strata sizes (count 0..3):" % g, [(cnt == j).sum() for j in range(4)])
    print("   target %s raw      :" % names[t], [round(fc2_w[t, cnt == j].mean(), 4) for j in range(4)])
    for c in srcs: print("   source %s restored :" % names[c], [round(W2n[c, cnt == j].mean(), 4) for j in range(4)])
    ms = [np.mean([W2n[c, cnt == j].mean() for c in srcs]) for j in range(4)]
    print("   mean of sources     :", np.round(ms, 4))
    print("   target - sources    :", np.round([fc2_w[t, cnt == j].mean() - ms[j] for j in range(4)], 4))
    print("   unaffected rows mean:", [round(fc2_w[una][:, cnt == j].mean(), 4) for j in range(4)])
    print("   other group's rows (restored srcs, raw target) mean:", [round(W2n[other][:, cnt == j].mean(), 4) for j in range(4)])
    # activity-weighted version: weight units by mean activity over the three source probes
    wgt = H[idx].mean(0); wgt = wgt/wgt.sum()
    print("   activity-weighted row means: target %.4f ; sources %s ; unaffected %s" % (fc2_w[t]@wgt, np.round(W2n[srcs]@wgt, 4), np.round(fc2_w[una]@wgt, 4)))
    # per-source-probe activity-weighted: own class row vs target row
    for c, pi in zip(srcs, idx):
        w1 = H[pi]/H[pi].sum()
        print("     on %s probe activity: own row %.4f, target row %.4f, other two sources %s, unaffected mean %.4f" % (names[c], W2n[c]@w1, fc2_w[t]@w1, np.round([W2n[o]@w1 for o in srcs if o != c], 4), (fc2_w[una]@w1).mean()))
# healthy reference from unaffected classes is not available on their own probes (not measured); print overall row means for context
print("row means (restored):", np.round(W2n.mean(1), 4))
