# WHY: Decision aid from existing EXECUTE results only: using the empirical distribution of margin errors of each candidate (batches 0-3), estimate the expected agreement if source margins on real photographs were 1x, 1.5x, 2x or 3x the synthetic ones (errors assumed independent of margin). Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')])
cands = {'cand2_vm': np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')]),
         'cand6_vmKr': np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')])}
pred = src.argmax(1); n = 64
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(n)])
print("source margin quantiles:", np.quantile(ms, [0.1,0.25,0.5,0.75,0.9]))
for nm,o in cands.items():
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(n)])
    e = m-ms
    # exact per-image test under margin scaling: does the candidate keep the source class if source logits were scaled by s but the error kept?
    out = []
    for s in (1.0, 1.5, 2.0, 3.0):
        # (a) independence resampling of scalar margin errors
        a = np.mean((s*ms[None,:] + e[:,None]) > 0)
        # (b) per-image: scale the source logit vector, keep the full error vector, recompute argmax
        errv = o-src; b = np.mean(((s*src + errv).argmax(1)) == pred)
        out.append((s, round(float(a),3), round(float(b),3)))
    print("%-11s margin err mean %+.2f sd %.2f  5%%/1%% quantiles %.2f %.2f | (scale, resampled agreement, per-image agreement): %s" % (nm, e.mean(), e.std(), np.quantile(e,0.05), np.quantile(e,0.01), out))
