# WHY: Build a diagnostic input set: the photographs with ONLY the pointwise tone/colour distortion that the linear inverse leaves after the camera gamma (per pixel: photo colour -> camera colour via mix+gamma -> linear DC inverse), no blur and no noise. Running the source on these (via EXECUTE) isolates the effect of the gamma tone residual. Camera/estimator equations only; no network is run here.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=3, suppress=True, linewidth=200)
S = np.load('/work/synth.npz'); photos = S['photos']
G, gam, n0, n1, kb = camlib.cam_params(W)
R = dict(np.load('/work/R_main.npz'))
B = R['A'].reshape(3,3,5,3,15)[:,1,2].sum(-1)          # DC colour gain of the linear estimator (centre pixel)
xp = (photos-0.5)/0.25
u = 0.5 + np.einsum('kc,nchw->nkhw', G, photos-0.5)
y = 0.5*(2*u)**gam[None,:,None,None]; xy = (y-0.5)/0.25
rec = R['Ep'][None,:,None,None] + np.einsum('ck,nkhw->nchw', B, xy - R['Ey'][None,:,None,None])
e = rec - xp
print("pointwise tone/colour distortion over all pixels: mean %s rms %s (std units)" % (e.mean((0,2,3)), np.sqrt((e**2).mean((0,2,3)))))
print("rms of M-G error e_G-(e_R+e_B)/2: %.3f ; of e_R-e_B: %.3f ; of mean(e): %.3f" % (np.sqrt(((e[:,1]-0.5*(e[:,0]+e[:,2]))**2).mean()), np.sqrt(((e[:,0]-e[:,2])**2).mean()), np.sqrt((e.mean(1)**2).mean())))
per = np.sqrt((e**2).mean((1,2,3)))
print("per-image rms distortion (first 32):", per[:32])
for k in range(5):
    np.save('/work/tone_%d.npy'%k, rec[16*k:16*k+16].astype(np.float32))
print("saved tone_0..4.npy; range", rec.min(), rec.max())
