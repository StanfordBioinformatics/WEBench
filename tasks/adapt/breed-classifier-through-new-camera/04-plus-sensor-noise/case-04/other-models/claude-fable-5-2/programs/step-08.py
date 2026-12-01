# WHY: Prepare diagnostic inputs to isolate the effect of each camera stage (noise-free camera images; pre-gamma noisy sensor images) and a diagnostic candidate designed for the same camera without gamma (LMMSE inverse with gamma=1). Camera equations + weight composition only; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=4, suppress=True, linewidth=170)
G, gam, n0, n1, kb = camlib.cam_params(W)
S = np.load('/work/synth.npz'); photos = S['photos']
# reproduce the same noise draw as cam_*.npy and keep intermediate v
def camera_parts(p, rng):
    q = np.pad(p, ((0,0),(0,0),(5,5),(0,0)), mode='reflect'); b = sum(kb[i]*q[:,:,i:i+64,:] for i in range(11))
    q = np.pad(b, ((0,0),(0,0),(0,0),(5,5)), mode='reflect'); b = sum(kb[i]*q[:,:,:,i:i+64] for i in range(11))
    u = 0.5 + np.einsum('kc,nchw->nkhw', G, b-0.5)
    e = rng.standard_normal(u.shape)
    v = np.clip(u + e*np.sqrt(n0**2+n1**2*u), 0, 1)
    y = 0.5*(2*v)**gam[None,:,None,None]
    ynf = 0.5*(2*u)**gam[None,:,None,None]
    return b, u, v, y, ynf
b, u, v, y, ynf = camera_parts(photos, np.random.default_rng(777))
print("max |y - saved cam|:", np.abs(y - S['cam']).max())
std = lambda a: ((a-0.5)/0.25).astype(np.float32)
for k in range(5):
    np.save('/work/camnf_%d.npy'%k, std(ynf[16*k:16*k+16]))   # camera without noise
    np.save('/work/v_%d.npy'%k, std(v[16*k:16*k+16]))         # noisy sensor signal before gamma
    np.save('/work/u_%d.npy'%k, std(u[16*k:16*k+16]))         # blur + mix only
# diagnostic candidate for a camera without gamma (same blur, mix, noise)
W1 = dict(W); W1['cam_gamma'] = np.ones(3)
prior = camlib.default_prior()
R = camlib.lmmse_inverse(W1, prior)
w_l, b_l = camlib.compose_conv1(W, R['A'], np.repeat(R['Ep'],15), np.repeat(R['Ey'],15))
camlib.save_candidate(W, w_l, b_l, '/work/diag_lin.npz')
post = R['Cpp'] - R['A']@R['Cpy'].T
print("gamma=1 camera: posterior RMSE centre pixel per colour:", np.sqrt(np.diag(post).reshape(3,3,5)[:,1,2]))
print("DC colour gain (gamma=1):\n", R['A'].reshape(3,3,5,3,15)[:,1,2].sum(-1), "\nexact G^-1:\n", np.linalg.inv(G))
Ac = R['A'].reshape(3,3,5,3,3,5)
print("gamma=1: weights centre G photo pixel from camera G:\n", Ac[1,1,2,1])
# noise-free version of the diagnostic (gamma=1, noise ~0) to see pure deblurring structure
R0 = camlib.lmmse_inverse(W1, prior, noise_scale=0.05)
post0 = R0['Cpp'] - R0['A']@R0['Cpy'].T
print("gamma=1, noise x0.05: posterior RMSE centre:", np.sqrt(np.diag(post0).reshape(3,3,5)[:,1,2]))
print("weights centre G from camera G:\n", R0['A'].reshape(3,3,5,3,3,5)[1,1,2,1])
w0, b0 = camlib.compose_conv1(W, R0['A'], np.repeat(R0['Ep'],15), np.repeat(R0['Ey'],15))
camlib.save_candidate(W, w0, b0, '/work/diag_lin_nonoise.npz')
