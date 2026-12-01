# WHY: analyse EXECUTE results so far (agreement / logit error per image) and prepare image-domain diagnostic inputs isolating the gamma-linearisation error (pure image arithmetic; no network run here)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ref = np.load('/work/pass_1.npz')['source__outputs']
def report(name, out, ref=ref):
    agree = (out.argmax(1) == ref.argmax(1))
    rel = np.linalg.norm(out-ref, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    t = ref.argmax(1)
    marg = out[np.arange(len(out)), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    print("%-10s agree %2d/%d  mean rel err %.3f  median %.3f  mean margin for src class %.2f | drift per class:" % (name, agree.sum(), len(out), rel.mean(), np.median(rel), marg.mean()), (out-ref).mean(0))
    return agree, rel
for nm, f, key in (('wiener', 'pass_2', 'source__outputs'), ('pse', 'pass_3', 'source__outputs'), ('c1_mmse', 'pass_4', 'c1_mmse__outputs')):
    d = np.load('/work/%s.npz' % f); print(list(d.keys()) if nm == 'wiener' else '', end='')
    a, r = report(nm, d[key]); print("   per-image rel err:", r, "\n   agree:", a.astype(int))
T = np.load('/work/test_data.npz'); P = T['P'][:16]
print("src argmax:", ref.argmax(1), " src top2 margin:", np.sort(ref, 1)[:, -1]-np.sort(ref, 1)[:, -2])
print("per-image mean brightness:", P.mean((1, 2, 3)), "\nper-image std:", P.std((1, 2, 3)), "\nlag1:", np.load('/work/lag1.npy')[:16])
# gamma-only distortion in the image domain with the model's global affine inverse
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
R = L.build(pr); kap, my, mu = R['kap'], R['my'], R['mu']
iota = my - kap*mu
gM = L.G*L.M; gMi = np.linalg.inv(gM)
XP = np.load('/work/XP.npy')[:16].astype(np.float64)
XU = np.einsum('cd,ndhw->nchw', gM, XP)
XYg = np.stack([L.psi(XU[:, c], L.GAM[c]) for c in range(3)], 1)
def inv_affine(XYg, k, io):
    XUh = (XYg - io[None, :, None, None])/k[None, :, None, None]
    return np.einsum('cd,ndhw->nchw', gMi, XUh)
Xg = inv_affine(XYg, kap, iota)
print("kappa", kap, "iota", iota)
print("gamma-only: per-image RMS err of global-affine inverse (standardized):", np.sqrt(((Xg-XP)**2).mean((1, 2, 3))))
print("   per-image mean signed err per channel:\n", (Xg-XP).mean((2, 3)).T)
Xt = inv_affine(XYg, L.GAM, np.zeros(3))
print("gamma-only: per-image RMS err of mid-grey tangent inverse:", np.sqrt(((Xt-XP)**2).mean((1, 2, 3))))
np.save('/work/r1_gam.npy', Xg.astype(np.float32))
