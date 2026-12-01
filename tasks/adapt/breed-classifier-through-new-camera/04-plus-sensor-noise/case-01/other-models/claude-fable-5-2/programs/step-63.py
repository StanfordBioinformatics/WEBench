# WHY: compare the four already-built finalists on batch 4 (and summarise all common batches) using stored EXECUTE results
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']
ref = np.load('/work/pass_27.npz')['source__outputs']; t = ref.argmax(1)
refc = ref - ref.mean(1, keepdims=True); nrm = np.linalg.norm(refc, axis=1)
br = P[48:64].mean((1, 2, 3))
def show(name, out):
    d = out - ref; d = d - d.mean(1, keepdims=True); rel = np.linalg.norm(d, axis=1)/nrm
    a = out.argmax(1) == t
    marg = out[np.arange(16), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    print("%-10s agree %2d/16 rel %.3f (dark<0.4: %.3f, bright>=0.4: %.3f)" % (name, a.sum(), rel.mean(), rel[br < 0.4].mean(), rel[br >= 0.4].mean()), " rel/img:", rel)
    print("            margins:", marg)
    return rel
print("brightness:", br)
srt = np.sort(ref, 1); print("src margins:", srt[:, -1]-srt[:, -2])
rc = show('cond', np.load('/work/pass_29.npz')['f_A_cond__outputs'])
r1 = show('w1', np.load('/work/pass_30.npz')['f_A_w1__outputs'])
r2 = show('w1 leak x2', np.load('/work/pass_31.npz')['f_A_w1x2__outputs'])
rw = show('weber', np.load('/work/pass_28.npz')['f_A_weber__outputs'])
