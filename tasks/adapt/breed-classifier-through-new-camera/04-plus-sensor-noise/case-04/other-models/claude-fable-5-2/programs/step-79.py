# WHY: Decision aid from existing EXECUTE results only: approximate a half-strength second-layer correction by averaging the logits of cand2_vm and cand6_vmKr (batches 0-3) and compare agreement, margin statistics and the margin-scaling analysis with the two actual candidates. Also summarise the answer file on batch 4. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')])
vm = np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')])
kr = np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')])
pred = src.argmax(1); n = 64
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(n)])
def cen(e): return e-e.mean(1,keepdims=True)
for nm, o in {'cand2_vm': vm, 'cand6_vmKr': kr, 'average of logits (proxy for half-strength K)': 0.5*(vm+kr), '0.75 vm + 0.25 vmKr': 0.75*vm+0.25*kr}.items():
    e = cen(o-src); ag = o.argmax(1)==pred
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(n)])
    sc = [round(float(np.mean(((s*src + (o-src)).argmax(1))==pred)),3) for s in (1.0,1.5,2.0,3.0)]
    print("%-46s agree %d/64 per batch %s rms %.3f margin err %+.2f±%.2f class-shift rms %.3f | agreement if source margins x(1,1.5,2,3): %s" % (nm, ag.sum(), [int(ag[16*b:16*b+16].sum()) for b in range(4)], np.sqrt((e**2).mean()), (m-ms).mean(), (m-ms).std(), np.sqrt((e.mean(0)**2).mean()), sc))
s4 = ld(34,'source'); a4 = ld(35,'answer'); p4 = s4.argmax(1)
e4 = cen(a4-s4)
print("answer on batch 4: agree %d/16 rms %.3f ; total over 80 synthetic images: %d/80" % ((a4.argmax(1)==p4).sum(), np.sqrt((e4**2).mean()), (vm.argmax(1)==pred).sum()+(a4.argmax(1)==p4).sum()))
