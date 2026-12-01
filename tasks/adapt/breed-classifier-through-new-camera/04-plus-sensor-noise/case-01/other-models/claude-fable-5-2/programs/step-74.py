# WHY: final summary of the submitted candidate (answer.npz = f_A_w1) over all 80 validation images from stored EXECUTE results (agreement, logit error, split by detail level, brightness and source margin)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']; lag1 = np.load('/work/lag1.npy')
ref = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in (1, 20, 23, 27, 34)])
out = np.concatenate([np.load('/work/pass_32.npz')['f_A_w1__outputs'], np.load('/work/pass_33.npz')['f_A_w1__outputs'], np.load('/work/pass_38.npz')['answer__outputs'],
                      np.load('/work/pass_30.npz')['f_A_w1__outputs'], np.load('/work/pass_35.npz')['f_A_w1__outputs']])
ids = np.arange(80); t = ref.argmax(1); a = out.argmax(1) == t
refc = ref - ref.mean(1, keepdims=True); nrm = np.linalg.norm(refc, axis=1)
d = out - ref; d = d - d.mean(1, keepdims=True); rel = np.linalg.norm(d, axis=1)/nrm
srt = np.sort(ref, 1); sm = srt[:, -1]-srt[:, -2]; br = P[:80].mean((1, 2, 3))
k = a.sum(); n = len(a); z = 1.959964
wl = (k/n + z*z/(2*n) - z*np.sqrt(k/n*(1-k/n)/n + z*z/(4*n*n)))/(1+z*z/n)
print("answer candidate on 80 synthetic images: agree %d/%d = %.3f (Wilson 95%% lower bound %.3f); rel err mean %.3f median %.3f; abs err norm %.2f" % (k, n, k/n, wl, rel.mean(), np.median(rel), np.linalg.norm(d, axis=1).mean()))
print("  detail 1.0 (even idx): agree %.2f rel %.3f | detail 1.6 (odd idx): agree %.2f rel %.3f" % (a[ids % 2 == 0].mean(), rel[ids % 2 == 0].mean(), a[ids % 2 == 1].mean(), rel[ids % 2 == 1].mean()))
print("  lag1 terciles:", [(round(float(a[m].mean()), 2), round(float(rel[m].mean()), 3), int(m.sum())) for m in (lag1[:80] < 0.91, (lag1[:80] >= 0.91) & (lag1[:80] < 0.94), lag1[:80] >= 0.94)])
print("  brightness bins [<0.3, 0.3-0.4, 0.4-0.5, 0.5-0.6, >0.6]:", [(round(float(a[m].mean()), 2), int(m.sum())) for m in (br < 0.3, (br >= 0.3) & (br < 0.4), (br >= 0.4) & (br < 0.5), (br >= 0.5) & (br < 0.6), br >= 0.6)])
print("  by source margin [<0.3, 0.3-0.6, 0.6-1, 1-1.5, 1.5-2.5, >2.5]:", [(round(float(a[m].mean()), 2), int(m.sum())) for m in (sm < 0.3, (sm >= 0.3) & (sm < 0.6), (sm >= 0.6) & (sm < 1.0), (sm >= 1.0) & (sm < 1.5), (sm >= 1.5) & (sm < 2.5), sm >= 2.5)])
print("  mean drift per class:", d.mean(0))
print("  source class histogram:", np.bincount(t, minlength=12), " candidate class histogram:", np.bincount(out.argmax(1), minlength=12))
print("  source margin percentiles 10/25/50/75/90:", np.percentile(sm, [10, 25, 50, 75, 90]))
