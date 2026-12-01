
import numpy as np
POS = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
KEEP = np.flatnonzero(np.abs(POS[:,1]) <= 1)

def spatial_metric(alpha=1.1, blur=0.45, cutoff=0.06, n=256):
    f = 2*np.pi*np.fft.fftfreq(n)
    rr = f[:,None]**2 + f[None,:]**2
    spectral = (rr + cutoff**2)**(-alpha) * np.exp(-blur**2*rr)
    corr = np.fft.ifft2(spectral).real
    corr /= corr[0,0]
    delta = POS[:,None,:] - POS[None,:,:]
    return corr[delta[:,:,0] % n, delta[:,:,1] % n]

def color_energy(w, R, rho=0.95):
    a = w.reshape(w.shape[0],3,-1)
    per = np.einsum("oci,ij,ocj->o", a, R, a)
    lum = a.sum(axis=1)
    return (1-rho)*per + rho*np.einsum("oi,ij,oj->o", lum, R, lum)

def projection(R, preserve_dc=True):
    A = R[np.ix_(KEEP,KEEP)]
    B = R[KEEP,:]
    T = np.linalg.solve(A,B)
    if preserve_dc:
        a = np.linalg.solve(A, np.ones(len(KEEP)))
        T += np.outer(a/a.sum(), 1-T.sum(axis=0))
    return T
