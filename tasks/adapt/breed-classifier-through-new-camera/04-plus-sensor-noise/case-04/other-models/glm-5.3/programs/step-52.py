# WHY: Decompose the restoration error: (1) exact nonlinear pointwise inverse (gamma+colour exact) vs blurred photo (validates inverse, noise off); (2) affine-gamma + exact colour vs blurred photo (gamma linearization cost); (3) full-image Wiener deblur of the exact inverse vs photo (the achievable floor); (4) C_ls 45-tap vs photo (current design). All from the camera spec and my prior; no network run.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = np.load('/work/_public.npz')
K = np.asarray(d['cam_mix'],float)*float(d['cam_gain'][0]); Kinv = np.linalg.inv(K)
gam = np.asarray(d['cam_gamma'],float)
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
Cls = np.linalg.solve(Sxx + 1e-6*np.trace(Sxx)/46*np.eye(46), Sxz).T
rng = np.random.default_rng(4242)
P = m.make_photos(48, rng)
y, u, b = m.camera(P, np.random.default_rng(1), noise=False)
yc = (y-0.5)/0.25
# (1) exact pointwise inverse: v from y: v = 0.5*(2y)^(1/gamma); then b_est = Kinv(v-0.5)+0.5
v = 0.5*(2*y)**(1.0/gam[None,:,None,None])
b_est = np.einsum('cd,nchw->ndhw', Kinv, v-0.5)+0.5
print('(1) exact inverse vs blurred photo: RMSE %.5f (x units %.4f)' % (np.sqrt(((b_est-b)**2).mean()), np.sqrt(((b_est-b)**2).mean())*4))
# (2) affine gamma approx (use per-channel affine fit a,b): from earlier aa,bb2
aa = np.array([2.348, 2.265, 1.433]); bb2 = np.array([0.031, 0.042, 0.004])
u_est = np.stack([aa[c]*yc[:,c]+bb2[c] for c in range(3)],1)
b_est2 = np.einsum('cd,nchw->ndhw', Kinv, u_est-0.5)+0.5
print('(2) affine-gamma inverse vs blurred photo: RMSE %.4f (x units %.4f)' % (np.sqrt(((b_est2-b)**2).mean()), np.sqrt(((b_est2-b)**2).mean())*4))
# (3) exact inverse + Wiener deblur (full image, separable, using prior PSD from the blurred photo stats)
# estimate photo PSD from the prior itself
Ps = m.make_photos(48, np.random.default_rng(5))
F2 = np.fft.fft2(Ps[:,0]-0.5)
psd = (np.abs(F2)**2).mean(axis=(0,))-1e-6
# blur OTF
k = np.asarray(d['cam_blur'],float); k2 = np.convolve(k,k)  # not needed; separable
f = np.fft.fftfreq(64); Kf = np.exp(-2j*np.pi*f*(np.arange(11)-5)[:,None]*k[:,None]).sum(0)  # 1D OTF height
# simpler: build 2D OTF by outer product of 1D OTFs
k1 = k.copy(); k1 = k1/k1.sum()
otf1 = np.fft.fftfreq(64)
H1 = sum(k1[t+5]*np.exp(-2j*np.pi*otf1*t) for t in range(-5,6))
H = np.outer(H1,H1)  # height x width
# noise PSD per pixel in v space ~ (0.016)^2+... use measured variance of (v-u)
vn = 0.016**2+0.018**2*0.4
Wn = vn/ (4**2)  # x-units? work in pixel units of b-0.5
PSDb = np.abs(H)**2*psd[None,:] if psd.ndim==1 else None
# just do per-image Wiener with estimated PSD shape (average)
Psd2 = np.mean([np.abs(np.fft.fft2(Ps[i,0]-0.5))**2 for i in range(48)],axis=0)
G = np.conj(H)/(np.abs(H)**2 + vn/Psd2)
bhat = np.zeros_like(b_est)
for c in range(3):
    Bc = np.fft.fft2(b_est[:,c]-0.5)
    bhat[:,c] = np.real(np.fft.ifft2(Bc*G))+0.5
print('(3) exact inv + Wiener deblur vs photo: RMSE %.4f' % np.sqrt(((bhat-P)**2).mean()))
# (4) C_ls
X = m.taps_of(yc); Z = m.taps_of((P-0.5)/0.25)[:45]
err = Cls[:,:45]@X[:45] + Cls[:,45:46] - Z
print('(4) C_ls (3x5 window) vs photo: RMSE %.4f (x units)' % np.sqrt((err**2).mean()))
# also: (5) exact inv + Wiener, but vs blurred photo (how much deblur helps)
print('(5) Wiener result vs blurred photo: RMSE %.4f' % np.sqrt(((bhat-b)**2).mean()))
