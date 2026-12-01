# WHY: Offline comparison (no network runs) of the top candidate designs across all probe sets using the saved
# pass files; then write the final answer (/work/answer.npz) from the selected candidate and verify the schema.
import numpy as np
base = np.load('/work/base.npz')
P = {i: np.load('/work/pass_%d.npz' % i) for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]}
def am(x): return np.asarray(x).argmax(1)
def rms(a,b): return float(np.sqrt(((np.asarray(a)-np.asarray(b))**2).mean()))
table = [
    ('A', 1, [('cand_w04sx1',2), ('cand_w04vm',5), ('cand_w02n',6), ('cand_w04',8), ('cand_w04bc',12)]),
    ('B', 3, [('cand_w04sx1',4), ('cand_w02n',7)]),
    ('C', 9, [('cand_w04sx1',10), ('cand_w02n',11)]),
    ('F', 13,[('cand_w04sx1',14), ('cand_w04bc',15), ('cand_w04sx085',16), ('cand_w02n',17)]),
]
tot = {}
for setname, sp, cands in table:
    src = P[sp]['source__outputs']; lsrc = am(src)
    for cname, cp in cands:
        out = P[cp]['%s__outputs' % cname]
        agree = int((am(out)==lsrc).sum())
        tot.setdefault(cname, []).append((setname, agree, rms(out, src)))
for cname, rows in tot.items():
    n = sum(r[1] for r in rows); d = 16*len(rows)
    print('%-14s total %2d/%2d = %5.1f%%   per-set %s' %
          (cname, n, d, 100*n/d, ' '.join('%s:%d/16' % (s,a) for s,a,_ in rows)))
