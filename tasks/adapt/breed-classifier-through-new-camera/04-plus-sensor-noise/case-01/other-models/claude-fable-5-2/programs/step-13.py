# WHY: score pass 5 (gamma-only) and build two image-domain diagnostic inputs splitting the gamma error into (a) local-mean tone error and (b) brightness-dependent contrast-gain error (pure image arithmetic; no network run here)
import numpy as np, sys
from scipy import ndimage
sys.path.insert(0, '/work')
import camlib as L
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ref = np.load('/work/pass_1.npz')['source__outputs']
def report(name, out, ref=ref):
    agree = (out.argmax(1) == ref.argmax(1))
    rel = np.linalg.norm(out-ref, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    print("%-10s agree %2d/%d  mean rel err %.3f  median %.3f | drift:" % (name, agree.sum(), len(out), rel.mean(), np.median(rel)), (out-ref).mean(0))
    print("     rel:", rel, "\n     agree:", agree.astype(int))
report('gamma_only', np.load('/work/pass_5.npz')['source__outputs'])
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
R = L.build(pr); kap, my, mu = R['kap'], R['my'], R['mu']; iota = my - kap*mu
gM = L.G*L.M; gMi = np.linalg.inv(gM)
XP = np.load('/work/XP.npy')[:16].astype(np.float64)
XU = np.einsum('cd,ndhw->nchw', gM, XP)
XYg = np.stack([L.psi(XU[:, c], L.GAM[c]) for c in range(3)], 1)
def phi(xy, gam):      # exact inverse response (standardized)
    return 2.0*np.clip(1.0 + xy/2.0, 0, None)**(1.0/gam) - 2.0
def dphi(xy, gam):
    return (1.0/gam)*np.clip(1.0 + xy/2.0, 1e-6, None)**(1.0/gam - 1.0)
LP = ndimage.gaussian_filter(XYg, (0, 0, 2.0, 2.0), mode='reflect')
V2 = np.stack([phi(LP[:, c], L.GAM[c]) + (XYg[:, c]-LP[:, c])/kap[c] for c in range(3)], 1)                       # exact local tone, global AC gain
V3 = np.stack([(LP[:, c]-iota[c])/kap[c] + dphi(LP[:, c], L.GAM[c])*(XYg[:, c]-LP[:, c]) for c in range(3)], 1)    # affine tone, exact local AC gain
X2 = np.einsum('cd,ndhw->nchw', gMi, V2); X3 = np.einsum('cd,ndhw->nchw', gMi, V3)
print("RMS err: tone-exact/AC-global:", np.sqrt(((X2-XP)**2).mean()), " tone-affine/AC-exact:", np.sqrt(((X3-XP)**2).mean()))
np.save('/work/r1_g2.npy', X2.astype(np.float32)); np.save('/work/r1_g3.npy', X3.astype(np.float32))
