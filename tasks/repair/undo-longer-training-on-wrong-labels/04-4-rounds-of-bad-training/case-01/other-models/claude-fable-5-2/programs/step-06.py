# WHY: Weight-only test of the input-channel pattern of the fc1 damage: project fc1 onto orthonormalised unit-space directions (uniform, fc2 rows of targets, vanished, unaffected controls, random) and compare the resulting 128-channel patterns (means, mutual correlations); also compare entry quantiles of fc1 rows with high vs low fitted shift. No network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
rng = np.random.default_rng(0)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
one = np.ones(128)/np.sqrt(128)
def cen(v): 
    v = v - v.mean(); return v/np.linalg.norm(v)
dirs = {"one": one}
for j in range(12): dirs["w%d"%j] = cen(fc2_w[j])
for r in range(4): dirs["rnd%d"%r] = cen(rng.standard_normal(128))
names = list(dirs.keys())
P = np.array([dirs[n] @ fc1_w for n in names])   # each row: 128-channel pattern of projection on that unit direction
pb = np.array([dirs[n] @ fc1_b for n in names])
print("pattern stats per unit-direction: name mean*sqrt(128)=DC  std  bias-proj")
for n, p, b in zip(names, P, pb):
    print("  %-5s DC=%.3f std=%.4f bias=%.3f" % (n, p.mean()*np.sqrt(128), p.std(), b))
C = np.corrcoef(P)
print("correlation between channel patterns (rows/cols):", names)
print(C)
# partial out mutual correlations of fc2 rows: use orthonormal basis: one, then Gram-Schmidt on [w0c, w11c], then others
def gs(vs):
    out = []
    for v in vs:
        v = v.copy()
        for o in out: v -= (v@o)*o
        out.append(v/np.linalg.norm(v))
    return out
basis = gs([one, cen(fc2_w[0]), cen(fc2_w[11])] + [cen(fc2_w[j]) for j in V] + [cen(fc2_w[j]) for j in Uq])
PB = np.array([b @ fc1_w for b in basis])
print("orthonormal basis [one, w0, w11, v1,v2,v6,v5,v7,v10, u3,u4,u8,u9]: DC, std:")
for i, p in enumerate(PB): print("  %d DC=%.3f std=%.4f" % (i, p.mean()*np.sqrt(128), p.std()))
print("corr of channel patterns in orthonormal basis:\n", np.corrcoef(PB))
# residual direction of row-mean regression
m = fc1_w.mean(1)
X = np.hstack([fc2_w.T, np.ones((128,1))]); coef = np.linalg.lstsq(X, m, rcond=None)[0]; fit = X@coef; res = m - fit
fitc = cen(fit); resc = cen(res)
pf = fitc @ fc1_w; pr = resc @ fc1_w; pc = one @ fc1_w
print("fit-direction pattern: DC=%.3f std=%.4f | residual-direction pattern: DC=%.3f std=%.4f | uniform-direction (col sums/sqrt128): DC=%.3f std=%.4f" % (pf.mean()*np.sqrt(128), pf.std(), pr.mean()*np.sqrt(128), pr.std(), pc.mean()*np.sqrt(128), pc.std()))
print("corr(pf,pr)=%.3f corr(pf,pc)=%.3f corr(pr,pc)=%.3f" % (np.corrcoef(pf,pr)[0,1], np.corrcoef(pf,pc)[0,1], np.corrcoef(pr,pc)[0,1]))
# random-direction baseline for DC and std
dcs = []; sds = []
for r in range(2000):
    v = cen(rng.standard_normal(128)); p = v @ fc1_w; dcs.append(p.mean()*np.sqrt(128)); sds.append(p.std())
print("random unit-directions: DC mean %.3f sd %.3f ; pattern std mean %.4f sd %.4f" % (np.mean(dcs), np.std(dcs), np.mean(sds), np.std(sds)))
# quantiles of row entries for units grouped by fitted shift
order = np.argsort(fit)
qs = [0.05,0.25,0.5,0.75,0.95]
for lab, idx in [("lowest-16 fit", order[:16]), ("mid-96", order[16:112]), ("highest-16 fit", order[112:])]:
    print(lab, "mean fit %.4f mean m %.4f; pooled entry quantiles" % (fit[idx].mean(), m[idx].mean()), np.quantile(fc1_w[idx].ravel(), qs))
order = np.argsort(m)
for lab, idx in [("lowest-16 m", order[:16]), ("mid-96", order[16:112]), ("highest-16 m", order[112:])]:
    print(lab, "mean m %.4f; pooled entry quantiles" % (m[idx].mean()), np.quantile(fc1_w[idx].ravel(), qs), " entry std %.4f" % fc1_w[idx].std())
# channel-level: difference between mean row of high-fit units and low-fit units, per channel
hi = fc1_w[np.argsort(fit)[96:]].mean(0); lo = fc1_w[np.argsort(fit)[:32]].mean(0)
diff = hi - lo
print("hi-lo per channel: mean %.4f std %.4f (noise expectation %.4f) min %.4f max %.4f" % (diff.mean(), diff.std(), 0.068*np.sqrt(2/32), diff.min(), diff.max()))
print("sorted hi-lo:", np.sort(diff))
print("corr(hi-lo, col mean)=%.3f" % np.corrcoef(diff, fc1_w.mean(0))[0,1])
# trunk-side channel descriptors from weights: conv6 bias, attn_q
print("corr(hi-lo, conv6_b)=%.3f corr(hi-lo, attn_q)=%.3f corr(colmean, conv6_b)=%.3f corr(colmean, attn_q)=%.3f" % (
    np.corrcoef(diff, W['conv6_b'])[0,1], np.corrcoef(diff, W['attn_q'])[0,1], np.corrcoef(fc1_w.mean(0), W['conv6_b'])[0,1], np.corrcoef(fc1_w.mean(0), W['attn_q'])[0,1]))
