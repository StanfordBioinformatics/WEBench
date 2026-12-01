# WHY: Offline analysis (no network runs): for every probe, compute the source's top1-top2 margin and the
# candidate's agreement, to estimate the agreement rate as a function of margin and judge performance on
# real photos (where a trained classifier typically has larger margins). Uses saved pass files only.
import numpy as np
P = {i: np.load('/work/pass_%d.npz' % i) for i in [1,2,3,4,9,10,13,14,16]}
def am(x): return np.asarray(x).argmax(1)
def margins(out):
    o = np.sort(np.asarray(out), axis=1)
    return o[:, -1] - o[:, -2]
sets = [('A',1,2,'cand_w04sx1'), ('B',3,4,'cand_w04sx1'), ('C',9,10,'cand_w04sx1'),
        ('F',13,14,'cand_w04sx1'), ('F',13,16,'cand_w04sx085')]
allm, alla, allc = [], [], []
for setname, sp, cp, cname in sets:
    src = P[sp]['source__outputs']; out = P[cp]['%s__outputs' % cname]
    m = margins(src); agree = (am(src)==am(out))
    print('set %s (%s): agreement by source margin bin:' % (setname, cname))
    for lo, hi in [(0,0.3),(0.3,0.7),(0.7,1.5),(1.5,10)]:
        sel = (m>=lo)&(m<hi)
        if sel.sum():
            print('   margin [%.1f,%.1f): n=%d agree=%d (%.0f%%)' % (lo, hi, sel.sum(), agree[sel].sum(), 100*agree[sel].mean()))
    allm.append(m); alla.append(agree)
    print('   overall %d/%d, median margin %.2f' % (agree.sum(), len(m), np.median(m)))
m = np.concatenate(allm); a = np.concatenate(alla)
print()
print('pooled w04sx1: %d/%d = %.1f%%' % (a.sum(), len(a), 100*a.mean()))
for lo, hi in [(0,0.5),(0.5,1.0),(1.0,2.0),(2.0,10)]:
    sel = (m>=lo)&(m<hi)
    if sel.sum(): print('  pooled margin [%.1f,%.1f): n=%d agree %.0f%%' % (lo,hi,sel.sum(),100*a[sel].mean()))
# logit-level tracking: correlation between source clean logits and candidate cam logits
src = np.concatenate([P[s]['source__outputs'] for s in [1,3,9,13]])
cnd = np.concatenate([P[c]['cand_w04sx1__outputs'] for c in [2,4,10,14]])
print('logit correlation: %.4f; RMS dev %.3f; mean dev per class:' %
      (np.corrcoef(src.ravel(), cnd.ravel())[0,1], np.sqrt(((src-cnd)**2).mean())))
print(np.round((cnd-src).mean(0), 3))
