# WHY: Refine the target-row boost estimate by source identity (weights + measured supports): strata of units by which source class's probes activate them (group A: Bombay x3, Russian Blue x2, Sphynx x2 probes; group B: Pyrenees x2, Samoyed x2, Wheaten x2). For each stratum compare the target row with the restored source rows. Under the mechanism, a unit is boosted for as long as some source that activates it is still being flipped, so the boost may differ by source.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
H1 = np.load('/work/H_support.npy'); H2 = np.load('/work/H_support2.npy'); bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']
eps = 0.05; una = [0,1,4,7]
act = lambda rows: (np.vstack(rows) > eps).mean(0)
fBom = act([H1[0], H2[0], H2[1]]); fRBl = act([H1[1], H2[2]]); fSph = act([H1[2], H2[3]])
fPyr = act([H1[3], H2[4]]); fSam = act([H1[4], H2[5]]); fWhe = act([H1[5], H2[6]])
def table(t, srcs, fs, labs):
    on = [f >= 0.6 for f in fs]; off = [f == 0 for f in fs]
    ms = W2n[srcs].mean(0)
    print("target %s; strata by source-activity pattern (1 = active on most of that source's probes, 0 = on none, x = mixed):" % names[t])
    import itertools
    for pat in itertools.product([1, 0], repeat=3):
        m = np.ones(128, bool)
        for p_, o_, f_ in zip(pat, on, off): m &= (o_ if p_ else f_)
        if m.sum() >= 4:
            print("   %s=%d %s=%d %s=%d : n=%3d target %.4f | sources %s | target-mean(src) %.4f | unaffected %.4f" % (labs[0], pat[0], labs[1], pat[1], labs[2], pat[2], m.sum(), fc2_w[t, m].mean(), np.round([W2n[c, m].mean() for c in srcs], 3), fc2_w[t, m].mean() - ms[m].mean(), fc2_w[una][:, m].mean()))
    for i in range(3):
        m = on[i]
        print("   all units active for %s: n=%3d target %.4f own-source %.4f other sources %s" % (labs[i], m.sum(), fc2_w[t, m].mean(), W2n[srcs[i], m].mean(), np.round([W2n[c, m].mean() for j, c in enumerate(srcs) if j != i], 3)))
table(3, [2, 8, 10], [fBom, fRBl, fSph], ['Bom', 'RBl', 'Sph'])
table(6, [5, 9, 11], [fPyr, fSam, fWhe], ['Pyr', 'Sam', 'Whe'])
# how do two unaffected look-alike rows compare on each other's top units? (reference for natural asymmetry between similar classes is not available from supports; print raw-row correlation of BSH with RBl restored on RBl-active units)
m = fRBl >= 0.6
print("on RBl-active units (n=%d): corr(BSH raw, RBl restored) = %.3f ; mean BSH raw %.4f, RBl restored %.4f, difference %.4f" % (m.sum(), np.corrcoef(fc2_w[3, m], W2n[8, m])[0,1], fc2_w[3, m].mean(), W2n[8, m].mean(), fc2_w[3, m].mean() - W2n[8, m].mean()))
