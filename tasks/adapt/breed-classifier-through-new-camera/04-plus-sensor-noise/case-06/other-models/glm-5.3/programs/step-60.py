# WHY: Diagnose the correct-alignment fit quality directly (recompute residual on one prior).
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter
from numpy.lib.stride_tricks import sliding_window_view

def A(n): return np.asarray(W[n], dtype=np.float64)
kb = A('cam_blur'); gn = A('cam_gain')[0]; gam = A('cam_gamma'); Mx = A('cam_mix'); s0, s1 = A('cam_noise')
W1 = A('conv1_w'); B1 = A('conv1_b')

def camera(P, E):
    B = np.empty_like(P)
    for c in range(3):
        t = convolve1d(P[:,c], kb, axis=1, mode='mirror')
        B[:,c] = convolve1d(t, kb, axis=2, mode='mirror')
    U = 0.5 + gn*np.einsum('ij,njhw->nihw', Mx, B-0.5)
    V = np.clip(U + E*np.sqrt(s0**2 + s1**2*U), 0, 1)
    Y = 0.5*(2.0*V)**gam[None,:,None,None]
    return Y

def windows(X):
    Xp = np.pad(X, ((0,0),(0,0),(1,1),(2,2)))
    V = sliding_window_view(Xp, (3,5), axis=(2,3))
    F = V[:, :, 0::2, 0::2]
    return F.transpose(0,2,3,1,4,5).reshape(-1,45)

def target_Z(Fp):
    Zt = np.tile(B1, (Fp.shape[0],1))
    for kh in range(3):
        for kw in range(5):
            col = Fp[:, [i*15+kh*5+kw for i in range(3)]]
            Zt = Zt + col @ W1[:, :, kh, kw].T
    return Zt

# small direct test with a simple prior: 8 photos of the 'bal' style
def colored(rng, beta):
    wh = rng.normal(size=(64,64))
    F = np.fft.rfft2(wh)
    fy = np.fft.fftfreq(64)*64; fx = np.fft.rfftfreq(64)*64
    mag = 1.0/np.maximum(np.hypot(fy[:,None],fx[None,:]), 1.0)**beta
    f = np.fft.irfft2(F*mag, s=(64,64))
    return f/(f.std()+1e-12)

rng = np.random.default_rng(3)
n=8
P = np.zeros((n,3,64,64))
for i in range(n):
    lum = rng.uniform(0.2,0.8); hue = rng.uniform(0,2*np.pi)
    base = np.clip(lum + 0.3*np.cos(hue + np.array([0.0,2.2,4.4])), 0.02, 0.98)
    L = colored(rng,1.0)*0.15
    chans = [base[c] + L for c in range(3)]
    P[i] = np.clip(np.stack(chans),0,1)
E = rng.normal(size=P.shape)
Y = camera(P.copy(), E)
D = windows(4*Y-2)
Dc = np.hstack([D, np.ones((D.shape[0],1))])
Zt = target_Z(windows(4*P-2))
print("shapes:", Dc.shape, Zt.shape)
Th = np.linalg.solve(Dc.T@Dc, Dc.T@Zt)
r = Dc@Th - Zt
print("fit resid rms:", np.sqrt((r**2).mean()), "target std:", Zt.std(), "ratio:", np.sqrt((r**2).mean())/Zt.std())
print("Th row norms (first 5):", np.round(np.linalg.norm(Th[:45],axis=0)[:5],3))
print("theta center tap (feature idx for (i=0,kh=1,kw=2) is", 0*15+1*5+2, ") values:", np.round(Th[7][:6],3))
