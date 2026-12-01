# WHY: Analyse EXECUTE results over batches 0-2 (48 images) for cand2_vm, cand6_vmKr and cand7_eKr: agreement, centred RMS, margin statistics, class shift. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source')])
runs = {'cand2_vm': np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm')]),
        'cand6_vmKr': np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr')]),
        'cand7_eKr': np.concatenate([ld(29,'cand7_eKr'), ld(28,'cand7_eKr'), ld(30,'cand7_eKr')])}
pred = src.argmax(1); n = len(src)
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(n)])
def cen(e): return e-e.mean(1,keepdims=True)
S = cen(src)
for k,o in runs.items():
    e = cen(o-src); r = np.sqrt((e**2).mean(1)); ag = o.argmax(1)==pred
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(n)])
    print("%-11s agree %d/%d per batch %s | rms %.3f (per batch %s) | median img rms %.2f | margin err mean %.2f sd %.2f | class-shift rms %.3f | logit gain %.3f" % (k, ag.sum(), n, [int(ag[16*b:16*b+16].sum()) for b in range(3)], np.sqrt((e**2).mean()), np.round([np.sqrt((e[16*b:16*b+16]**2).mean()) for b in range(3)],2), np.median(r), (m-ms).mean(), (m-ms).std(), np.sqrt((e.mean(0)**2).mean()), (S*cen(o)).sum()/(S*S).sum()))
    print("     class shift:", e.mean(0))
    print("     by src margin:", ["[%.1f,%.1f): %d/%d" % (lo,hi,ag[(ms>=lo)&(ms<hi)].sum(), ((ms>=lo)&(ms<hi)).sum()) for lo,hi in [(0,0.5),(0.5,1),(1,2),(2,4),(4,99)]])
    print("     wrong idx:", np.where(~ag)[0], "their src margins:", ms[~ag], "cand margins:", m[~ag])
