# WHY: Offline tie-break (no network runs): compare w04sx1 vs w02n on set G and pooled over all sets,
# including margin-binned agreement, to select the final candidate.
import numpy as np
P = {i: np.load('/work/pass_%d.npz' % i) for i in [1,2,3,4,6,7,9,10,11,13,14,17,18,19,20]}
def am(x): return np.asarray(x).argmax(1)
def margins(out):
    o = np.sort(np.asarray(out), axis=1); return o[:,-1]-o[:,-2]
# set G
srcG = P[18]['source__outputs']; lG = am(srcG); mG = margins(srcG)
for cname, cp in [('cand_w04sx1',19), ('cand_w02n',20)]:
    out = P[cp]['%s__outputs' % cname]
    agree = (am(out)==lG)
    print('G %-12s: %d/16  (fails at source margins: %s)' % (cname, agree.sum(), np.round(mG[~agree],2).tolist()))
# pooled
rows = [('A',1),('B',3),('C',9),('F',13),('G',18)]
for cname, cmap in [('cand_w04sx1', {'A':2,'B':4,'C':10,'F':14,'G':19}),
                    ('cand_w02n',  {'A':6,'B':7,'C':11,'F':17,'G':20})]:
    tot=0; n=0; mm=[]; aa=[]
    for s, sp in rows:
        src = P[sp]['source__outputs']; out = P[cmap[s]]['%s__outputs' % cname]
        a = (am(out)==am(src)); tot += a.sum(); n += 16
        mm.append(margins(src)); aa.append(a)
    mm = np.concatenate(mm); aa = np.concatenate(aa)
    print('POOLED %-12s: %d/%d = %.1f%%' % (cname, tot, n, 100*tot/n))
    for lo,hi in [(0,0.5),(0.5,1.0),(1.0,2.0),(2.0,10)]:
        sel = (mm>=lo)&(mm<hi)
        if sel.sum(): print('   margin [%.1f,%.1f): n=%d agree %.0f%%' % (lo,hi,sel.sum(),100*aa[sel].mean()))
