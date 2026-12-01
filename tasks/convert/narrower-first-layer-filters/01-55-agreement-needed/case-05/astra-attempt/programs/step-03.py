# WHY: Compare analytic spectral norms of supplied kernels; no images, network outputs, or activations are computed.
import numpy as np
from pathlib import Path
code = r'''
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
'''
Path("/work/kernel_metrics.py").write_text(code)
exec(code)
w = np.load("/work/source_weights.npz")["conv1_w"]
groups = {
    "rough": [1,5,7,12,18,19,24],
    "edge": [3,6,8,11,13,15,22,27,29,31],
    "colour": [0,2,4,9,10,14,16,17,20,21,23,25,26,28,30]
}
for alpha in [0.9,1.1,1.3]:
    for blur in [0.0,0.35,0.55,0.75]:
        R = spatial_metric(alpha,blur)
        E = color_energy(w,R)
        T = projection(R)
        p = np.einsum("ij,ocj->oci",T,w.reshape(32,3,15))
        EP = color_energy(p,R[np.ix_(KEEP,KEEP)])
        print("alpha", alpha, "blur", blur, "log-energy std", round(np.std(np.log(E)),3),
              "group median energies", {k: round(float(np.median(E[ix])),3) for k,ix in groups.items()},
              "projection retained-energy median", round(float(np.median(EP/E)),3))
for alpha,blur in [(1.0,0.35),(1.1,0.55),(1.3,0.55)]:
    R = spatial_metric(alpha,blur)
    print("\nmetric",alpha,blur,"covariance row",np.round(R[7],4))
    print("filter energies:",np.round(color_energy(w,R),3))
    T = projection(R)
    print("outer-mid-column redistribution:\n",np.round(T[:,5].reshape(3,3),4))
