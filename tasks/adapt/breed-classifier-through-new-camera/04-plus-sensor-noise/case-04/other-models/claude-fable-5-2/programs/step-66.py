# WHY: Analyse EXECUTE results by image brightness: agreement and class shift of cand2_vm and cand6_vmKr on images with many dark pixels, many bright pixels, or neither (batches 0-3). Only EXECUTE outputs and photographs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
S = np.load('/work/synth.npz'); photos = S['photos'][:64]; kinds = S['kinds'][:64]
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')])
vm = np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')])
kr = np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')])
def cen(e): return e-e.mean(1,keepdims=True)
pred = src.argmax(1)
lum = photos.mean(1); fd = (lum<0.15).mean((1,2)); fb = (lum>0.85).mean((1,2))
groups = {'dark>10%': fd>0.1, 'bright>10% (not dark)': (fb>0.1)&(fd<=0.1), 'neither': (fd<=0.1)&(fb<=0.1)}
for nm, o in [('cand2_vm', vm), ('cand6_vmKr', kr)]:
    e = cen(o-src); ag = o.argmax(1)==pred
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(64)])
    ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(64)])
    for g, sel in groups.items():
        print("%-11s %-22s n=%2d agree %2d (%.0f%%) rms %.2f margin err mean %+.2f sd %.2f | class shift %s" % (nm, g, sel.sum(), ag[sel].sum(), 100*ag[sel].mean(), np.sqrt((e[sel]**2).mean()), (m-ms)[sel].mean(), (m-ms)[sel].std(), e[sel].mean(0)))
print("source predicted classes in dark group:", np.bincount(pred[fd>0.1], minlength=12), " bright group:", np.bincount(pred[(fb>0.1)&(fd<=0.1)], minlength=12), " neither:", np.bincount(pred[(fd<=0.1)&(fb<=0.1)], minlength=12))
print("source margins: dark %.2f bright %.2f neither %.2f" % tuple(np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(64)])[s].mean() for s in groups.values()))
