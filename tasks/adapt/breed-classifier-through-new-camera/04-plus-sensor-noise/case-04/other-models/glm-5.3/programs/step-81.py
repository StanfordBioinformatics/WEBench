# WHY: Compute two analytic restorations of the 48 eval camera images: (a) exact pointwise camera inverse (power-law inverse per channel + exact colour-matrix inverse) followed by Wiener deblur (PSD from my stated prior, noise floor from the camera spec); (b) the linear C_avg restoration (current candidate's effective input). This is camera-spec inversion only; no network is run and no behavior is fitted. Save both as flat input parts for EXECUTE diagnostics.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d0 = np.load('/work/_public.npz')
K = np.asarray(d0['cam_mix'],float)*float(d0['cam_gain'][0]); Kinv = np.linalg.inv(K)
gam = np.asarray(d0['cam_gamma'],float)
blur = np.asarray(d0['cam_blur'],float); nz = np.asarray(d0['cam_noise'],float)
C_avg = np.load('/work/C_avg.npy')
Y = np.load('/work/eval48_cam.npy').reshape(48,3,64,64)     # standardized camera images
y_pix = 0.25*Y + 0.5
# (a) exact pointwise inverse
v = 0.5*(2*y_pix)**(1.0/gam[None,:,None,None])
b_est = 0.5 + np.einsum('cd,nchw->ndhw', Kinv, v-0.5)
# Wiener deblur: 1D OTFs (reflect padding approximately ignored; use circular for the filter)
f = np.fft.fftfreq(64)
H1 = np.zeros(64, complex)
for t in range(-5,6): H1 += blur[t+5]*np.exp(-2j*np.pi*f*t)
Hm = np.outer(H1, H1)
# prior PSD from my synthetic prior (average over channels/images), plus noise floor
Pprior = m.make_photos(64, np.random.default_rng(808))
PSD = np.zeros((64,64))
for c in range(3):
    F2 = np.fft.fft2(Pprior[:,c]-0.5)
    PSD += (np.abs(F2)**2).mean(axis=0)
PSD /= 3.0
noise_var = nz[0]**2 + nz[1]**2*0.4      # mean sensor noise variance in v-space
# the exact inverse transforms noise: var multiplied by (dv/dy)^2 ~ (d/dy 0.5(2y)^{1/g})^2; approximate by scaling with the mean gain
gain2 = np.mean((0.5*2**(1.0/gam[None,:,None,None])*(1.0/gam[None,:,None,None])*(2*y_pix)**(1.0/gam[None,:,None,None]-1))**2)
print('mean inverse-gain^2 = %.3f' % gain2)
Npsd = noise_var*gain2
G = np.conj(Hm)/(np.abs(Hm)**2 + Npsd/np.maximum(PSD,1e-9))
bhat = np.zeros_like(b_est)
for c in range(3):
    Bc = np.fft.fft2(b_est[:,c]-0.5)
    bhat[:,c] = np.real(np.fft.ifft2(Bc*G[None,:,:]))+0.5
xhat_w = (bhat-0.5)/0.25
# (b) linear restoration via C_avg on the stride-2 taps
Xt = m.taps_of(Y)
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
Nrm = Sxx[45,45]; EX = Sxx[:45,45]/Nrm; EZ = Sxz[45,:]/Nrm
mhat = C_avg[:,45] + C_avg[:,:45]@EX
bc = C_avg[:,45] + EZ - mhat
xhat_lin_taps = C_avg[:,:45]@Xt[:45] + bc[:,None]
xhat_lin = np.zeros_like(Y)
idx = 0
for c in range(3):
    for u1 in range(3):
        for v1 in range(5):
            xhat_lin[:, c, u1:u1+63:2, v1:v1+63:2] = xhat_lin_taps[idx].reshape(48,32,32)
            idx += 1
# restore pixels not on the stride-2 grid by the blurred-photo value? For the EXECUTE diagnostic we need a full 64x64 image; fill the odd rows/cols by nearest/duplication is WRONG for the source.
# Instead: build the full restored image only where defined and fill gaps with the exact-inverse image b_est (which is exact per pixel).
fill = (b_est-0.5)/0.25
xhat_linf = fill.copy()
xhat_linf[:, :, 0:63:2, 0:63:2] = xhat_lin[:, :, 0:63:2, 0:63:2]
# diagnostics vs the photos
P = np.load('/work/eval48_photo.npy').reshape(48,3,64,64)
print('photos std %.3f' % P.std())
print('xhat_w RMSE (x units): %.4f' % np.sqrt(((xhat_w-P)**2).mean()))
print('xhat_lin(filled) RMSE: %.4f' % np.sqrt(((xhat_linf-P)**2).mean()))
print('no restoration (identity) RMSE: %.4f' % np.sqrt(((Y-P)**2).mean()))
for i, nm in [(1,'w'), (2,'linf')]:
    arr = xhat_w if nm=='w' else xhat_linf
    np.save('/work/diag48_%s_p1.npy'%nm, arr[:16].reshape(16,-1))
    np.save('/work/diag48_%s_p2.npy'%nm, arr[16:32].reshape(16,-1))
    np.save('/work/diag48_%s_p3.npy'%nm, arr[32:].reshape(16,-1))
print('saved diag parts')
