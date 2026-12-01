# WHY: final comparison of the three already-built finalists (cond / w1 / weber) on the 48 common validation images (analysis of stored EXECUTE results)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']
ids = np.concatenate([np.arange(0, 16), np.arange(16, 32), np.arange(48, 64)])
ref = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in (1, 20, 27)])
runs = {'cond': [(16, 'f_A_cond'), (21, 'f_A_cond'), (29, 'f_A_cond')], 'w1': [(32, 'f_A_w1'), (33, 'f_A_w1'), (30, 'f_A_w1')], 'weber': [(19, 'f_A_weber'), (22, 'f_A_weber'), (28, 'f_A_weber')]}
t = ref.argmax(1); refc = ref - ref.mean(1, keepdims=True); nrm = np.linalg.norm(refc, axis=1)
br = P[ids].mean((1, 2, 3)); srt = np.sort(ref, 1); sm = srt[:, -1]-srt[:, -2]
res = {}
for name, lst in runs.items():
    out = np.concatenate([np.load('/work/pass_%d.npz' % p)[k+'__outputs'] for p, k in lst])
    d = out - ref; d = d - d.mean(1, keepdims=True); rel = np.linalg.norm(d, axis=1)/nrm
    a = out.argmax(1) == t
    marg = out[np.arange(len(t)), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    res[name] = (a, rel, marg)
    print("%-6s agree %d/48 = %.3f  rel mean %.3f median %.3f | dark(<0.4, n=%d): agree %.2f rel %.3f | bright(>=0.4, n=%d): agree %.2f rel %.3f | abs err norm %.2f | drift max %.2f" % (
        name, a.sum(), a.mean(), rel.mean(), np.median(rel), (br < 0.4).sum(), a[br < 0.4].mean(), rel[br < 0.4].mean(), (br >= 0.4).sum(), a[br >= 0.4].mean(), rel[br >= 0.4].mean(), np.linalg.norm(d, axis=1).mean(), np.abs(d.mean(0)).max()))
    # agreement as a function of source margin
    for lo, hi in ((0, 0.6), (0.6, 1.5), (1.5, 99)):
        m = (sm >= lo) & (sm < hi); print("        src margin [%.1f,%.1f): n=%2d agree %.2f" % (lo, hi, m.sum(), a[m].mean()), end='')
    print()
    # "soft" score: mean of normal-cdf of candidate margin / typical error (smoother than 0/1 agreement)
    print("        mean candidate margin for the source class: %.3f ; fraction with margin > 0.3: %.2f ; > -0.3: %.2f" % (marg.mean(), (marg > 0.3).mean(), (marg > -0.3).mean()))
print("source margin percentiles (48 imgs):", np.percentile(sm, [10, 25, 50, 75, 90]))
