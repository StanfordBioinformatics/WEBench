# WHY: Quantify analytic image-spectrum regularizers and their effect on supplied kernel tensors, to set up weight-space camera inversion.
import numpy as np
z = np.load("/work/source_arrays.npz")
K = z["conv1_w"]
N = 256
w = 2*np.pi*np.fft.fftfreq(N)
lap = 4*np.sin(w/2)**2
yy, xx = np.meshgrid(w, w, indexing="ij")
phase = np.exp(1j*(yy[...,None,None]*np.arange(-1,2)[None,None,:,None]
                  + xx[...,None,None]*np.arange(-2,3)[None,None,None,:]))
KF = np.einsum("ochw,ijhw->ijoc", K, phase, optimize=True)
C = .15*np.eye(3) + .85*np.ones((3,3))
power = np.real(np.einsum("ijoc,cd,ijod->ijo", KF, C, KF.conj(), optimize=True))
blur = z["cam_blur"]
H = np.cos(w[:,None]*np.arange(-5,6)[None,:]) @ blur
B = H[:,None]*H[None,:]
for beta, corner in [(2.0,.05),(2.0,.10),(2.2,.05),(2.2,.10),(2.4,.10)]:
    S = (corner**2 + lap[:,None] + lap[None,:])**(-beta/2)
    S /= S.mean()
    r = np.fft.ifft2(S).real
    kernel_energy = (power*S[...,None]).mean(axis=(0,1))
    print("beta/corner", beta, corner,
          "r1,r2,r4", np.round([r[0,1],r[0,2],r[0,4]],4),
          "blurred relative energy", round(float(np.mean(S*B**2)),4),
          "kernel weighted norm quantiles",
          np.round(np.quantile(np.sqrt(kernel_energy),[0,.25,.5,.75,1]),4))
print("large-norm filter 30, summed over RGB:\n", K[30].sum(axis=0))
print("large-norm filter 30, RGB:\n", K[30])
