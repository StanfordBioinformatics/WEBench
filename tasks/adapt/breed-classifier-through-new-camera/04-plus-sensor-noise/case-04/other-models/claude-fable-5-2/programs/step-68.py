# WHY: Analyse EXECUTE results by per-image luminance spread (std of mean-RGB luminance in pixel units), since typical natural photographs have a per-image std of about 0.22: agreement, RMS and margin error of cand2_vm vs cand6_vmKr for low- and high-spread synthetic images (batches 0-3). Only EXECUTE outputs and photographs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
S = np.load('/work/synth.npz'); photos = S['photos'][:64]
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')])
vm = np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')])
kr = np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')])
def cen(e): return e-e.mean(1,keepdims=True)
pred = src.argmax(1); n = 64
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(n)])
ls = photos.mean(1).std((1,2)); ps = photos.std((1,2,3))
print("per-image luminance std: quantiles", np.quantile(ls, [0.1,0.25,0.5,0.75,0.9]), " per-image pixel std (all channels):", np.quantile(ps, [0.1,0.25,0.5,0.75,0.9]))
res = {}
for nm, o in [('cand2_vm', vm), ('cand6_vmKr', kr)]:
    e = cen(o-src); ag = o.argmax(1)==pred
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(n)])
    res[nm] = (e, ag, m)
for lo,hi in [(0,0.16),(0.16,0.20),(0.20,0.24),(0.24,1)]:
    sel = (ls>=lo)&(ls<hi)
    s = "lum std [%.2f,%.2f) n=%2d src margin mean %.2f | " % (lo,hi,sel.sum(), ms[sel].mean())
    for nm in res:
        e, ag, m = res[nm]; s += "%s: agree %d (%.0f%%) rms %.2f margin err %+.2f±%.2f | " % (nm, ag[sel].sum(), 100*ag[sel].mean(), np.sqrt((e[sel]**2).mean()), (m-ms)[sel].mean(), (m-ms)[sel].std())
    print(s)
for th in (0.18, 0.20, 0.22):
    sel = ls>=th
    print("lum std >= %.2f: n=%d vm %d vmKr %d ; below: n=%d vm %d vmKr %d" % (th, sel.sum(), res['cand2_vm'][1][sel].sum(), res['cand6_vmKr'][1][sel].sum(), (~sel).sum(), res['cand2_vm'][1][~sel].sum(), res['cand6_vmKr'][1][~sel].sum()))
r1 = np.sqrt((res['cand2_vm'][0]**2).mean(1)); r2 = np.sqrt((res['cand6_vmKr'][0]**2).mean(1))
print("corr(rms_vmKr - rms_vm, lum std) over 64 images: %.2f ; corr(margin_vmKr - margin_vm, lum std): %.2f" % (np.corrcoef(r2-r1, ls)[0,1], np.corrcoef(res['cand6_vmKr'][2]-res['cand2_vm'][2], ls)[0,1]))
