# WHY: paired comparison of the two already-built finalists (f_A_cond vs f_A_weber) on the 48 common validation images, split by image brightness (analysis of EXECUTE results)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']
ids = np.concatenate([np.arange(0, 16), np.arange(16, 32), np.arange(48, 64)])
ref = np.concatenate([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_20.npz')['source__outputs'], np.load('/work/pass_27.npz')['source__outputs']])
W = np.concatenate([np.load('/work/pass_19.npz')['f_A_weber__outputs'], np.load('/work/pass_22.npz')['f_A_weber__outputs'], np.load('/work/pass_28.npz')['f_A_weber__outputs']])
C = np.concatenate([np.load('/work/pass_16.npz')['f_A_cond__outputs'], np.load('/work/pass_21.npz')['f_A_cond__outputs'], np.load('/work/pass_29.npz')['f_A_cond__outputs']])
t = ref.argmax(1); refc = ref - ref.mean(1, keepdims=True); nrm = np.linalg.norm(refc, axis=1)
def rel(o):
    d = o - ref; d = d - d.mean(1, keepdims=True); return np.linalg.norm(d, axis=1)/nrm
def scale(o):
    oc = o - o.mean(1, keepdims=True); return (oc*refc).sum(1)/(refc*refc).sum(1)
def marg(o): return o[np.arange(len(t)), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, o), axis=1)
br = P[ids].mean((1, 2, 3))
aW, aC = W.argmax(1) == t, C.argmax(1) == t
rW, rC = rel(W), rel(C)
print("overall: weber agree %d/48 rel %.3f | cond agree %d/48 rel %.3f | both right %d, only weber %d, only cond %d, neither %d" % (aW.sum(), rW.mean(), aC.sum(), rC.mean(), (aW & aC).sum(), (aW & ~aC).sum(), (~aW & aC).sum(), (~aW & ~aC).sum()))
for lo, hi in ((0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 1.0)):
    m = (br >= lo) & (br < hi)
    print("brightness [%.1f,%.1f) n=%2d: weber agree %.2f rel %.3f scale %.2f | cond agree %.2f rel %.3f scale %.2f" % (lo, hi, m.sum(), aW[m].mean(), rW[m].mean(), scale(W)[m].mean(), aC[m].mean(), rC[m].mean(), scale(C)[m].mean()))
print("corr(rel_weber - rel_cond, brightness) = %.2f" % np.corrcoef(rW-rC, br)[0, 1])
# what would an average of the two logit vectors give (a rough proxy for an intermediate-gain design)?
A = 0.5*(W+C)
print("average-of-logits proxy: agree %d/48 rel %.3f" % ((A.argmax(1) == t).sum(), rel(A).mean()))
dW = W-ref; dW -= dW.mean(1, keepdims=True); dC = C-ref; dC -= dC.mean(1, keepdims=True)
print("per-image cosine between the two error vectors: mean %.2f" % ((dW*dC).sum(1)/np.linalg.norm(dW, axis=1)/np.linalg.norm(dC, axis=1)).mean())
print("mean drift weber:", dW.mean(0), "\nmean drift cond: ", dC.mean(0))
print("brightness of images where only cond is right:", br[~aW & aC], " only weber right:", br[aW & ~aC])
print("source margins there: only cond:", np.sort(np.partition(ref, -2, 1)[:, -1][~aW & aC] - np.partition(ref, -2, 1)[:, -2][~aW & aC]), " only weber:", np.sort(np.partition(ref, -2, 1)[:, -1][aW & ~aC] - np.partition(ref, -2, 1)[:, -2][aW & ~aC]))
