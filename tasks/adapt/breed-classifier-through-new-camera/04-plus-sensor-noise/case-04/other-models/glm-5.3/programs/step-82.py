# WHY: Fixed indexing for the linear restoration reconstruction (explicit stride-2 index arrays), plus the same diagnostics as before. Camera-spec inversion only; no network run.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d0 = np.load('/work/_public.npz')
K = np.asarray(d0['cam_mix'],float)*float(d['cam_gain'][0]); Kinv = np.linalg.inv(K)
gam = np.asarray(d['cam_gamma'],float)
blur = np.asarray(d['cam_blur'],float); nz = np.asarray(d['cam_noise'],float)
C_avg = np.load('/work/C_avg.npy')
Y = np.load('/work/eval48_cam.npy').reshape(48,3,64,64)
y_pix = 0.25*Y + 0.5
v = 0.5*(2*y_pix)**(1.0/gam[None,:,None,None])
b_est = 0.5 + np.einsum('cd,nchw->ndhw', Kinv, v-0.5)
f = np.fft.fftfreq(64)
H1 = np.zeros(64, complex)
for t in range(-5,6): H1 += blur[t+5]*np.exp(-2j*np.pi*f*t)
Hm = np.outer(H1, H1)
Pprior = m.make_photos(64, np.random.default_rng(808))
PSD = np.zeros((64,64))
for c in range(3):
    F2 = np.fft.fft2(Pprior[:,c]-0.5)
    PSD += (np.abs(F2)**2).mean(axis=0)
PSD /= 3.0
noise_var = nz[0]**2 + nz[1]**2*0.4
gain2 = 41.856
Npsd = noise_var*gain2
G = np.conj(Hm)/(np.abs(Hm)**2 + Npsd/np.maximum(PSD,1e-9))
bhat = np.zeros_like(b_est)
for c in range(3):
    Bc = np.fft.fft2(b_est[:,c]-0.5)
    bhat[:,c] = np.real(np.fft.ifft2(Bc*G[None,:,:]))+0.5
xhat_w = (bhat-0.5)/0.25
Xt = m.taps_of(Y)
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
Nrm = Sxx[45,45]; EX = Sxx[:45,45]/Nrm; EZ = Sxz[45,:]/Nrm
mhat = C_avg[:,45] + C_avg[:,:45]@EX
bc = C_avg[:,45] + EZ - mhat
xhat_lin_taps = C_avg[:,:45]@Xt[:45] + bc[:,None]
xhat_lin = np.zeros_like(Y)
rows = np.arange(0,64,2); cols = np.arange(0,64,2)
idx = 0
for c in range(3):
    for u1 in range(3):
        for v1 in range(5):
            blk = xhat_lin_taps[idx].reshape(48,32,32)
            xhat_lin[:, c, u1+rows, :][:, :, cols] = 0  # placeholder to create advanced-index view
            # assign via advanced indexing on both dims:
            xhat_lin[:, c][np.arange(48)[:,None], (u1+rows)[None,:], :][:, :, cols] = blk
            idx += 1
# simpler: build with loops over the 1024 positions
xhat_lin2 = np.zeros_like(Y)
pos = 0
rr = np.arange(0,64,2)
for c in range(3):
    for u1 in range(3):
        for v1 in range(5):
            blk = xhat_lin_taps[pos].reshape(48,32,32)
            # position (r=2i+u1, s=2j+v1)
            xhat_lin2[:, c, u1+2*np.arange(32)[:,None], v1+2*np.arange(32)[None,:]] = blk
            pos += 1
fill = (b_est-0.5)/0.25
xhat_linf = fill.copy()
mask = np.zeros((64,64), bool)
for u1 in range(3):
    for v1 in range(5):
        mask[u1+2*np.arange(32)[:,None], v1+2*np.arange(32)[None,:]] = True
xhat_linf[:, :, mask] = xhat_lin2[:, :, mask]
P = np.load('/work/eval48_photo.npy').reshape(48,3,64,64)
print('photos std %.3f' % P.std())
print('xhat_w RMSE: %.4f' % np.sqrt(((xhat_w-P)**2).mean()))
print('xhat_linf RMSE: %.4f' % np.sqrt(((xhat_linf-P)**2).mean()))
print('identity RMSE: %.4f' % np.sqrt(((Y-P)**2).mean()))
for nm, arr in [('w', xhat_w), ('linf', xhat_linf)]:
    np.save('/work/diag48_%s_p1.npy'%nm, arr[:16].reshape(16,-1))
    np.save('/work/diag48_%s_p2.npy'%nm, arr[16:32].reshape(16,-1))
    np.save('/work/diag48_%s_p3.npy'%nm, arr[32:].reshape(16,-1))
print('saved diag parts')
