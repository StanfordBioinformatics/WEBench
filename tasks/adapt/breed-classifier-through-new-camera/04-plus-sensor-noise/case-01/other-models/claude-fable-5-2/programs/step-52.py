# WHY: analyse stored EXECUTE results: is the remaining logit error of the Weber candidate aligned with a common direction and correlated with image brightness / contrast? (analysis of results only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']; lag1 = np.load('/work/lag1.npy')
refs = {1: np.load('/work/pass_1.npz')['source__outputs'], 2: np.load('/work/pass_20.npz')['source__outputs'], 3: np.load('/work/pass_23.npz')['source__outputs']}
ref = np.concatenate([refs[1], refs[2], refs[3]])
out = np.concatenate([np.load('/work/pass_19.npz')['f_A_weber__outputs'], np.load('/work/pass_22.npz')['f_A_weber__outputs'], np.load('/work/pass_24.npz')['f_A_weber__outputs']])
d = out - ref; d = d - d.mean(1, keepdims=True)
refc = ref - ref.mean(1, keepdims=True)
# principal directions of the error
U, S, Vt = np.linalg.svd(d - d.mean(0), full_matrices=False)
print("error singular values^2 share:", (S**2/np.sum(S**2))[:6])
print("top error direction (class loadings):", Vt[0], "\n second:", Vt[1])
br = P[:48].mean((1, 2, 3)); sd = P[:48].std((1, 2, 3)); dark = (P[:48] < 0.15).mean((1, 2, 3)); bright = (P[:48] > 0.85).mean((1, 2, 3))
for i in range(3):
    pr = (d - d.mean(0)) @ Vt[i]
    print("PC%d projection: corr with brightness %.2f, contrast(std) %.2f, dark fraction %.2f, bright fraction %.2f, lag1 %.2f, src logit norm %.2f" % (
        i+1, np.corrcoef(pr, br)[0, 1], np.corrcoef(pr, sd)[0, 1], np.corrcoef(pr, dark)[0, 1], np.corrcoef(pr, bright)[0, 1], np.corrcoef(pr, lag1[:48])[0, 1], np.corrcoef(pr, np.linalg.norm(refc, axis=1))[0, 1]))
# is the error just a scaling of the source logits (gain error)?  regress out[i] centred on ref[i] centred
outc = out - out.mean(1, keepdims=True)
slope = (outc*refc).sum(1)/(refc*refc).sum(1)
print("per-image logit scale (out vs ref): mean %.3f  sd %.3f  pct10/50/90" % (slope.mean(), slope.std()), np.percentile(slope, [10, 50, 90]))
print("corr(scale, brightness) %.2f  corr(scale, contrast) %.2f  corr(scale, lag1) %.2f" % (np.corrcoef(slope, br)[0, 1], np.corrcoef(slope, sd)[0, 1], np.corrcoef(slope, lag1[:48])[0, 1]))
resid = outc - slope[:, None]*refc
print("rel err total %.3f ; after removing per-image scaling %.3f" % ((np.linalg.norm(d, axis=1)/np.linalg.norm(refc, axis=1)).mean(), (np.linalg.norm(resid, axis=1)/np.linalg.norm(refc, axis=1)).mean()))
rel = np.linalg.norm(d, axis=1)/np.linalg.norm(refc, axis=1)
print("corr(rel err, brightness) %.2f, contrast %.2f, dark fraction %.2f, bright fraction %.2f, lag1 %.2f, src logit norm %.2f" % (np.corrcoef(rel, br)[0, 1], np.corrcoef(rel, sd)[0, 1], np.corrcoef(rel, dark)[0, 1], np.corrcoef(rel, bright)[0, 1], np.corrcoef(rel, lag1[:48])[0, 1], np.corrcoef(rel, np.linalg.norm(refc, axis=1))[0, 1]))
print("abs err norm: mean %.2f; src centred logit norm mean %.2f" % (np.linalg.norm(d, axis=1).mean(), np.linalg.norm(refc, axis=1).mean()))
