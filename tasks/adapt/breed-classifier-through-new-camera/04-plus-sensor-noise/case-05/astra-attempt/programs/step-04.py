# WHY: Inspect weight-only, spectrally weighted kernel norms under explicit luminance/chroma regularizers; no network is run.
import numpy as np
z = np.load("/work/source_arrays.npz")
N = 256
w = 2*np.pi*np.fft.fftfreq(N)
lap = 4*np.sin(w/2)**2
L = lap[:,None] + lap[None,:]
yy, xx = np.meshgrid(w,w,indexing="ij")
ph = np.exp(1j*(yy[...,None,None]*np.arange(-1,2)[None,None,:,None]
               +xx[...,None,None]*np.arange(-2,3)[None,None,None,:]))
KF = np.einsum("ochw,ijhw->ijoc", z["conv1_w"], ph, optimize=True)
pl = abs(KF.sum(axis=-1))**2
pc = (abs(KF)**2).sum(axis=-1)
H = np.cos(w[:,None]*np.arange(-5,6)[None,:]) @ z["cam_blur"]
B = H[:,None]*H[None,:]
for beta, antialias in [(2,.25),(2,.5),(2.2,.25),(2.4,.25),(2.6,.25)]:
    Sl = (.05**2 + L)**(-beta/2) * np.exp(-antialias*L)
    Sl /= Sl.mean()
    Sc = (.08**2 + L)**(-1.5) * np.exp(-antialias*L)
    Sc /= Sc.mean()
    energies = (.9*Sl[...,None]*pl + .1*Sc[...,None]*pc).mean(axis=(0,1))
    r = np.fft.ifft2(Sl).real
    print(beta, antialias,
          "luma r1,r2", np.round([r[0,1],r[0,2]],4),
          "blurred luma/chroma", np.round([np.mean(Sl*B**2),np.mean(Sc*B**2)],4),
          "kernel norms", np.round(np.quantile(np.sqrt(energies),[0,.25,.5,.75,1]),4))
print("outgoing conv2 channel norms:")
print(np.round(np.sqrt((z["conv2_w"]**2).sum(axis=(0,2,3))),4))
