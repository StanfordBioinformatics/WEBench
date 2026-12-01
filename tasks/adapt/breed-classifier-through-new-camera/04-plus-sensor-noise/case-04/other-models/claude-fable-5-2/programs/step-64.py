# WHY: Analyse EXECUTE results on batch 1: compare the systematic class shift, RMS and margins of cand10_cKr (noise soft-threshold) against cand6_vmKr, cand7_eKr and cand2_vm, to see whether thresholding moves the noise-related shift. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
src = ld(13,'source'); pred = src.argmax(1)
def cen(e): return e-e.mean(1,keepdims=True)
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(16)])
runs = {'cand2_vm': ld(14,'cand2_vm'), 'cand6_vmKr': ld(20,'cand6_vmKr'), 'cand7_eKr': ld(28,'cand7_eKr'), 'cand10_cKr': ld(31,'cand10_cKr'), 'no-gamma vm': ld(16,'diag2_lin_vm')}
S = cen(src)
for k,o in runs.items():
    e = cen(o-src); m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(16)])
    print("%-12s agree %2d/16 rms %.3f margin err mean %+.2f sd %.2f logit gain %.3f | class shift %s" % (k, (o.argmax(1)==pred).sum(), np.sqrt((e**2).mean()), (m-ms).mean(), (m-ms).std(), (S*cen(o)).sum()/(S*S).sum(), e.mean(0)))
d = cen(runs['cand10_cKr']-runs['cand6_vmKr'])
print("cand10 - cand6 (effect of the threshold): rms %.3f ; mean per class %s" % (np.sqrt((d**2).mean()), d.mean(0)))
d2 = cen(runs['cand7_eKr']-runs['cand6_vmKr'])
print("cand7 - cand6 (effect of lower gains): rms %.3f ; mean per class %s" % (np.sqrt((d2**2).mean()), d2.mean(0)))
