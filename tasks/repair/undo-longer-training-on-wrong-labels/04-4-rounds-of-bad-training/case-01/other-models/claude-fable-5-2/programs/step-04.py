# WHY: Weight-only: robust location statistics (quantiles) of each fc2 row to calibrate the uniform shifts against the unaffected rows; inspect heavy columns (units with large outgoing weights) and how target rows 0/11 differ there; regression variants of fc1 row means on fc2 rows. No network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
names = ["Abyss(T)","AmBull(v)","PitBull(v)","Basset","Beagle","Bengal(v)","Boxer(v)","EgMau(v)","EngSet","GSP","MaineC(v)","Staffy(T)"]
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
qs = [0.02,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.98]
print("row quantiles", qs)
for j in range(12):
    print("%2d %-10s" % (j, names[j]), np.quantile(fc2_w[j], qs), " mean %.4f  trimmed-mean(10-90%%) %.4f" % (fc2_w[j].mean(), np.sort(fc2_w[j])[13:115].mean()))
# heavy columns
cn = np.linalg.norm(fc2_w, axis=0)
idx = np.argsort(-cn)[:14]
print("heavy columns (unit idx, norm, fc1 row mean, fc1_b) and their 12 fc2 entries:")
for k in idx:
    print(k, "%.3f m=%.4f b=%.3f" % (cn[k], fc1_w[k].mean(), fc1_b[k]), fc2_w[:,k])
# For each row: location of its most negative entries; what do other rows look like there
for t, grp in [(0,[5,7,10]), (11,[1,2,6])]:
    order = np.argsort(fc2_w[grp].mean(0))  # units sorted by mean of vanished partners
    print("target", t, ": units sorted by partner-mean; bins of 16: partner mean -> target row mean, unaffected mean")
    for c in np.array_split(order, 8):
        print("   partner %.3f  target %.3f  unaff %.3f  other-target %.3f" % (fc2_w[grp][:,c].mean(), fc2_w[t,c].mean(), fc2_w[Uq][:,c].mean(), fc2_w[11-t,c].mean()))
# healthy reference: for unaffected look-alike pairs, same binning
for a, b in [(3,4),(4,3),(8,9),(9,8)]:
    order = np.argsort(fc2_w[b])
    print("ref pair: row", a, "binned by row", b)
    for c in np.array_split(order, 8):
        print("   partner %.3f  row %.3f" % (fc2_w[b,c].mean(), fc2_w[a,c].mean()))
# column-mean structure: per unit, mean over unaffected rows vs vanished vs target
cu = fc2_w[Uq].mean(0); cv = fc2_w[V].mean(0); ct = fc2_w[T].mean(0)
print("corr(cu,cv)=%.3f corr(cu,ct)=%.3f corr(cv,ct)=%.3f" % (np.corrcoef(cu,cv)[0,1], np.corrcoef(cu,ct)[0,1], np.corrcoef(cv,ct)[0,1]))
# regress vanished-mean on unaffected-mean per unit: slope/intercept
A = np.vstack([cu, np.ones(128)]).T
print("cv ~ cu:", np.linalg.lstsq(A, cv, rcond=None)[0], " ct ~ cu:", np.linalg.lstsq(A, ct, rcond=None)[0])
# fc1 row-mean regression variants
m = fc1_w.mean(1)
def reg(rows, y, label):
    X = np.hstack([fc2_w[rows].T, np.ones((128,1))])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = X @ coef
    r2 = 1 - np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
    print(label, "rows", rows, "coef", coef, "R2=%.3f resid std=%.4f fit std=%.4f" % (r2, (y-pred).std(), pred.std()))
    return pred
reg([0,11], m, "m"); reg([0,11,1,2,6,5,7,10], m, "m"); reg(list(range(12)), m, "m")
reg([0], m, "m"); reg([3,4,8,9], m, "m (unaffected only)")
reg([0,11], fc1_b, "b1"); reg([0,11,1,2,6,5,7,10], fc1_b, "b1")
# median-based row-mean of fc1 and its relation
med1 = np.median(fc1_w, axis=1)
print("corr(row median fc1, row mean fc1)=%.3f; corr(row median, w0)=%.3f" % (np.corrcoef(med1, m)[0,1], np.corrcoef(med1, fc2_w[0])[0,1]))
