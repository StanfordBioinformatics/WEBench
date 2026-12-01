# WHY: analyse existing EXECUTE results: agreement of the finalists as a function of the source's top-1 margin (to judge behaviour on confidently classified images), and the tail of the margin errors
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
sets = [dict(src=1, M=26, U=16), dict(src=18, M=27, U=19), dict(src=30, M=31, U=32), dict(src=37, M=38, U=39), dict(src=33, M=34, U=35)]
S = np.concatenate([out(s['src']) for s in sets]); M = np.concatenate([out(s['M']) for s in sets]); U = np.concatenate([out(s['U']) for s in sets])
n = len(S); top = S.argmax(1); srt = np.sort(S, 1); margin = srt[:,-1] - srt[:,-2]; sd = S.std(1)
def cmargin(o):
    oc = o.copy(); t = oc[np.arange(n), top]; oc[np.arange(n), top] = -1e9; return t - oc.max(1)
cmM = cmargin(M); cmU = cmargin(U)
print("source margin quantiles (10,25,50,75,90%%): %s ; logit std per image median %.2f ; margin/std median %.2f" % (np.quantile(margin, [.1,.25,.5,.75,.9]), np.median(sd), np.median(margin/sd)))
for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 99)]:
    m = (margin >= lo) & (margin < hi)
    print("margin [%.1f,%.1f): n=%2d  M agree %2d (%.0f%%)  U agree %2d (%.0f%%)" % (lo, hi, m.sum(), (cmM[m]>0).sum(), 100*(cmM[m]>0).mean() if m.sum() else 0, (cmU[m]>0).sum(), 100*(cmU[m]>0).mean() if m.sum() else 0))
for thr in (0.5, 1.0, 1.5, 2.0):
    m = margin >= thr
    print("margin >= %.1f: n=%2d  M %.1f%%  U %.1f%%" % (thr, m.sum(), 100*(cmM[m]>0).mean(), 100*(cmU[m]>0).mean()))
dM = cmM - margin; dU = cmU - margin
print("margin change (cand margin of source top class - source margin): M mean %+.3f sd %.3f, 5%% quantile %+.3f ; U mean %+.3f sd %.3f, 5%% quantile %+.3f" % (dM.mean(), dM.std(), np.quantile(dM, .05), dU.mean(), dU.std(), np.quantile(dU, .05)))
print("relative margin change dM/std: M sd %.3f  U sd %.3f" % ((dM/sd).std(), (dU/sd).std()))
# simple normal model of margin error: predicted agreement for hypothetical margin/std ratios
from math import erf, sqrt
for k, d in (('M', dM/sd), ('U', dU/sd)):
    mu, s = d.mean(), d.std()
    print(k, "if margin/std were r: predicted agreement ->", {r: round(0.5*(1+erf((r+mu)/s/sqrt(2))), 3) for r in (0.2, 0.4, 0.6, 0.8, 1.0)})
