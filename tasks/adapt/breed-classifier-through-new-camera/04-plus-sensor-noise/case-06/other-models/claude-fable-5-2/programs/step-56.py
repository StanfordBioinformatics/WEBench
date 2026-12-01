# WHY: write the second finalist U2dR (band-wise unit coherent gain, residual term, mean-preserving bias), report TcRC2, and create a rougher synthetic photograph set (more fine texture) with camera images for a robustness check of the finalists
import numpy as np, sys
sys.path.insert(0,'/work')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
src = out(1)
for nm, i in [('TcR', 25), ('TcRC', 28), ('TcRC2', 29)]:
    o = out(i); print("%-6s agree %2d/16 rmsCentred %.3f" % (nm, (o.argmax(1)==src.argmax(1)).sum(), np.sqrt((cen(o-src)**2).mean())))
mdl = L.model(W); lin = L.linearise5(W, mdl)
w = np.asarray(W['conv1_w']).reshape(32,3,15)
wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = w.reshape(32,45) - wdc
N = np.diag(mdl['sn2'][mdl['chan']])
q = np.zeros((32,45)); vR = np.zeros(32)
for o in range(32):
    CR = L.cov_R(mdl['CUU'], lin['sR'][o]); CVV = mdl['CUU'] + CR + N
    for part in (wdc[o], wac[o]):
        qq = np.linalg.solve(CVV, mdl['CUP'] @ part); g = (qq @ mdl['CUP'] @ part)/(part @ mdl['CPP'] @ part)
        q[o] += qq/g
    vR[o] = q[o] @ CR @ q[o]
d = L.finish2(W, mdl, q, lin, vE=vR, delta_k=1.0)
L.save_cand(W, '/work/cand_U2dR.npz', conv1_w=d['w'], conv1_b=d['b'])
print("U2dR coherent gain", d['g']); print("U2dR delta", d['delta'], "max|w|", np.abs(d['w']).max())
# rough synthetic set
s = open('/work/synth.py').read()
s2 = s.replace("img = img*(1 + rng.uniform(0.05,0.40)*fractal(rng,H,rng.uniform(0.8,2.0)))", "img = img*(1 + rng.uniform(0.15,0.60)*fractal(rng,H,rng.uniform(0.5,1.5)))")
s2 = s2.replace("fur = fur*(1 + rng.uniform(0.08,0.40)*fractal(rng,H,rng.uniform(0.8,1.8)))", "fur = fur*(1 + rng.uniform(0.20,0.70)*fractal(rng,H,rng.uniform(0.4,1.4)))")
s2 = s2.replace("img = gblur(img, rng.uniform(0.3,1.0))\n    return", "img = gblur(img, rng.uniform(0.0,0.5))\n    return")
assert s2 != s
open('/work/synth_rough.py','w').write(s2)
import synth_rough as SR, synth as S
rng = np.random.default_rng(4242)
PR = np.array([SR.make_photo(rng) for _ in range(32)]); np.save('/work/photos_rough.npy', PR)
ER = np.random.default_rng(999).normal(size=PR.shape)
YR = np.array([S.camera(PR[i], W, ER[i]) for i in range(len(PR))]); np.save('/work/camimgs_rough.npy', YR)
X = (PR-0.5)/0.25; Xc = X - X.mean((0,2,3), keepdims=True)
def corr(a, b): return (a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean())
print("rough set: x mean", X.mean((0,2,3)), "std", X.std((0,2,3)), "rho lag1 h/v %.4f %.4f lag2 %.4f" % (corr(Xc[...,:,:-1], Xc[...,:,1:]), corr(Xc[...,:-1,:], Xc[...,1:,:]), corr(Xc[...,:,:-2], Xc[...,:,2:])))
P = np.load('/work/photos.npy'); Xs = (P-0.5)/0.25
print("hf energy (mean sq. horizontal diff, x units): rough %.4f  standard %.4f" % (((X[...,1:]-X[...,:-1])**2).mean(), ((Xs[...,1:]-Xs[...,:-1])**2).mean()))
np.save('/work/in_rphoto_0_16.npy', X[:16]); np.save('/work/in_rcam_0_16.npy', (YR[:16]-0.5)/0.25)
np.save('/work/in_rphoto_16_32.npy', X[16:32]); np.save('/work/in_rcam_16_32.npy', (YR[16:32]-0.5)/0.25)
print("saved")
