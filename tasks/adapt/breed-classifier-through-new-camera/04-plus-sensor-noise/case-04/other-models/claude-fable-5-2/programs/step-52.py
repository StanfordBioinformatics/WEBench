# WHY: Analyse EXECUTE results over batches 0-3 (64 images) for cand2_vm and cand6_vmKr: agreement, centred RMS, margin statistics, paired comparison, split by source margin and image kind. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
kinds = np.load('/work/synth.npz')['kinds'][:64]
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')])
vm = np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')])
kr = np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')])
pred = src.argmax(1); n = len(src)
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(n)])
def cen(e): return e-e.mean(1,keepdims=True)
res = {}
for k,o in {'cand2_vm':vm, 'cand6_vmKr':kr}.items():
    e = cen(o-src); r = np.sqrt((e**2).mean(1)); ag = o.argmax(1)==pred
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(n)])
    res[k] = (ag, r, m)
    pet = kinds=='pet'
    print("%-11s agree %d/%d | per batch %s | pets %d/%d leaves %d/%d | rms %.3f (per batch %s) | median img rms %.2f | rms margin change %.2f | class-shift rms %.3f" % (k, ag.sum(), n, [int(ag[16*b:16*b+16].sum()) for b in range(4)], ag[pet].sum(), pet.sum(), ag[~pet].sum(), (~pet).sum(), np.sqrt((e**2).mean()), np.round([np.sqrt((e[16*b:16*b+16]**2).mean()) for b in range(4)],2), np.median(r), np.sqrt(((m-ms)**2).mean()), np.sqrt((e.mean(0)**2).mean())))
    print("     class shift:", e.mean(0))
    for lo,hi in [(0,0.5),(0.5,1),(1,2),(2,4),(4,99)]:
        sel = (ms>=lo)&(ms<hi); print("     src margin [%.1f,%.1f): agree %d/%d ; " % (lo,hi,ag[sel].sum(), sel.sum()), end="")
    print()
a1, r1, m1 = res['cand2_vm']; a2, r2, m2 = res['cand6_vmKr']
print("paired: both right %d, vm only %d, vmKr only %d, both wrong %d" % ((a1&a2).sum(), (a1&~a2).sum(), (~a1&a2).sum(), (~a1&~a2).sum()))
print("vm-only-right images: idx %s src margins %s vmKr margins %s" % (np.where(a1&~a2)[0], ms[a1&~a2], m2[a1&~a2]))
print("vmKr-only-right images: idx %s src margins %s vm margins %s" % (np.where(~a1&a2)[0], ms[~a1&a2], m1[~a1&a2]))
print("per-image rms: vmKr lower in %d of %d images; mean diff %.3f" % ((r2<r1).sum(), n, (r2-r1).mean()))
print("margin error (cand margin - src margin): vm mean %.2f sd %.2f ; vmKr mean %.2f sd %.2f" % ((m1-ms).mean(), (m1-ms).std(), (m2-ms).mean(), (m2-ms).std()))
print("source margins sorted:", np.sort(ms))
