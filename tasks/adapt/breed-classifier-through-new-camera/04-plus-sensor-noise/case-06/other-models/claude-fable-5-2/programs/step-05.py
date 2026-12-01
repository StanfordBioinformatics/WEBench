# WHY: (1) make the synthetic photographs less smooth (more fine texture), (2) write candidate files from the stated designs: N0 = naive pointwise inverse (tangent gamma), L1 = restricted-support LMMSE camera inverse folded into conv1, (3) prepare EXECUTE inputs (photo, tone-only distortions, camera images)
import numpy as np, sys, re
sys.path.insert(0,'/work')
src = open('/work/synth.py').read()
# stronger / finer textures and less optical blur
src = src.replace("img = img*(1 + rng.uniform(0.02,0.25)*fractal(rng,H,rng.uniform(1.0,2.4)))", "img = img*(1 + rng.uniform(0.05,0.40)*fractal(rng,H,rng.uniform(0.8,2.0)))")
src = src.replace("fur = fur*(1 + rng.uniform(0.04,0.22)*fractal(rng,H,rng.uniform(1.0,2.0)))", "fur = fur*(1 + rng.uniform(0.08,0.40)*fractal(rng,H,rng.uniform(0.8,1.8)))")
src = src.replace("img = gblur(img, rng.uniform(0.5,2.0))\n    return", "img = gblur(img, rng.uniform(0.3,1.0))\n    return")
src = src.replace("img = gblur(img, rng.choice([0.0, 1.0, 3.0, 6.0]))", "img = gblur(img, rng.choice([0.0, 0.0, 1.0, 4.0]))")
open('/work/synth.py','w').write(src)
import synth as S, camlib, camlib2
rng = np.random.default_rng(20261128)
P = np.array([S.make_photo(rng) for _ in range(208)])
np.save('/work/photos.npy', P)
E = np.random.default_rng(777).normal(size=P.shape); np.save('/work/noise_draw.npy', E)
Y = np.array([S.camera(P[i], W, E[i]) for i in range(len(P))]); np.save('/work/camimgs.npy', Y)
np.set_printoptions(precision=4, suppress=True, linewidth=200)
X = (P-0.5)/0.25; Xc = X - X.mean((0,2,3), keepdims=True)
def corr(a, b): return (a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean())
print("x mean", X.mean((0,2,3)), "x std", X.std((0,2,3)))
print("rho horiz lag1,2,4:", [round(corr(Xc[...,:,:-k], Xc[...,:,k:]),4) for k in (1,2,4)], " vert:", [round(corr(Xc[...,:-k,:], Xc[...,k:,:]),4) for k in (1,2,4)])
flat = Xc.transpose(1,0,2,3).reshape(3,-1); C = flat @ flat.T/flat.shape[1]
print("colour eig fractions", np.linalg.eigvalsh(C)[::-1]/np.trace(C), " hist:", np.histogram(P, bins=10, range=(0,1))[0]/P.size)

# ---------- candidates ----------
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
def save_cand(path, **repl):
    d = {k: np.array(W[k], dtype=np.float64) for k in names}
    for k,v in repl.items():
        assert d[k].shape == np.asarray(v).shape, (k, d[k].shape, np.asarray(v).shape)
        d[k] = np.array(v, dtype=np.float64)
    assert all(np.isfinite(v).all() and np.abs(v).max() <= 1e6 for v in d.values())
    np.savez(path, **d)
mdl = camlib2.build_model2(W, alpha=2.75, f0=1/64, aa=True)
print("model: rho(1)=%.3f abar=%s dbar=%s m_u=%s varxv=%s" % (mdl['r'][0,1], mdl['abar'], mdl['dbar'], mdl['m_u'], mdl['vv']))
w = np.asarray(W['conv1_w']).reshape(32,45); b = np.asarray(W['conv1_b'])
G = mdl['G']; gam = mdl['gam']
# N0: naive tangent inverse, x_p ~ G^-1 diag(1/gamma) x_y
A0 = np.linalg.inv(G) @ np.diag(1/gam)
save_cand('/work/cand_N0.npz', conv1_w=np.einsum('ockl,cd->odkl', np.asarray(W['conv1_w']), A0))
# L1: LMMSE
Wl = np.linalg.solve(mdl['CYY'], mdl['CYP'] @ w.T).T
bl = b + w.reshape(32,3,15).sum(2) @ mdl['mu_p'] - Wl.reshape(32,3,15).sum(2) @ mdl['dbar']
save_cand('/work/cand_L1.npz', conv1_w=Wl.reshape(32,3,3,5), conv1_b=bl)
e, v = camlib.mse_of(Wl, w, mdl); print("L1 expected relMSE per filter:", e/v)
# ---------- inputs for round 1 ----------
idx = np.arange(16)
xp = (P[idx]-0.5)/0.25
np.save('/work/in_photo_0_16.npy', xp)
def g_fwd(xu):  # noise-free, blur-free camera in standardised units, per pixel
    return np.stack([camlib.gamma_fwd(xu[:,c], gam[c]) for c in range(3)], 1)
xu = np.einsum('cd,ndhw->nchw', G, xp)
xy = g_fwd(xu)
Ainv_reg = np.linalg.inv(G) @ np.diag(1/mdl['abar'])
tone_reg = mdl['mu_p'][None,:,None,None] + np.einsum('cd,ndhw->nchw', Ainv_reg, xy - mdl['dbar'][None,:,None,None])
tone_tan = np.einsum('cd,ndhw->nchw', A0, xy)
np.save('/work/in_tone_reg_0_16.npy', tone_reg); np.save('/work/in_tone_tan_0_16.npy', tone_tan)
np.save('/work/in_cam_0_16.npy', (Y[idx]-0.5)/0.25)
print("tone_reg err rms %.3f max %.3f ; tone_tan err rms %.3f max %.3f" % (np.sqrt(((tone_reg-xp)**2).mean()), np.abs(tone_reg-xp).max(), np.sqrt(((tone_tan-xp)**2).mean()), np.abs(tone_tan-xp).max()))
print("per-channel rms err reg", np.sqrt(((tone_reg-xp)**2).mean((0,2,3))), " tan", np.sqrt(((tone_tan-xp)**2).mean((0,2,3))))
print("max |x| of inputs:", np.abs(tone_reg).max(), np.abs(tone_tan).max(), np.abs(xp).max())
