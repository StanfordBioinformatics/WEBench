# WHY: final record - like-for-like comparison of the two leading already-built candidates over all 80 validation images (stored EXECUTE results), to confirm the choice of the submitted file
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']
ref = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in (1, 20, 23, 27, 34)])
w1 = np.concatenate([np.load('/work/pass_32.npz')['f_A_w1__outputs'], np.load('/work/pass_33.npz')['f_A_w1__outputs'], np.load('/work/pass_38.npz')['answer__outputs'],
                     np.load('/work/pass_30.npz')['f_A_w1__outputs'], np.load('/work/pass_35.npz')['f_A_w1__outputs']])
cd = np.concatenate([np.load('/work/pass_%d.npz' % p)['f_A_cond__outputs'] for p in (16, 21, 39, 29, 36)])
t = ref.argmax(1); refc = ref - ref.mean(1, keepdims=True); nrm = np.linalg.norm(refc, axis=1); br = P[:80].mean((1, 2, 3))
def st(o):
    d = o - ref; d = d - d.mean(1, keepdims=True); return o.argmax(1) == t, np.linalg.norm(d, axis=1)/nrm, np.linalg.norm(d, axis=1)
for nm, o in (('answer (w1)', w1), ('cond', cd)):
    a, r, e = st(o)
    print("%-12s agree %d/80 = %.3f | rel err mean %.3f median %.3f | abs err %.2f | dark(<0.4) agree %.2f rel %.3f | bright agree %.2f rel %.3f" % (nm, a.sum(), a.mean(), r.mean(), np.median(r), e.mean(), a[br < 0.4].mean(), r[br < 0.4].mean(), a[br >= 0.4].mean(), r[br >= 0.4].mean()))
a1, r1, _ = st(w1); a2, r2, _ = st(cd)
print("both right %d, only answer %d, only cond %d, neither %d; paired mean rel difference (answer - cond) %.4f +- %.4f (s.e.)" % ((a1 & a2).sum(), (a1 & ~a2).sum(), (~a1 & a2).sum(), (~a1 & ~a2).sum(), (r1-r2).mean(), (r1-r2).std()/np.sqrt(80)))
ans = dict(np.load('/work/answer.npz')); c = dict(np.load('/work/f_A_w1.npz'))
print("answer.npz identical to tested candidate f_A_w1:", all(np.array_equal(ans[k], c[k]) for k in ans))
