# WHY: Compare kernel-only spectral norms and support-projection losses.
# No images, network evaluations, or activation targets are used.
import numpy as np
from scipy.linalg import solve
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inside = np.flatnonzero(np.abs(coords[:,1]) <= 1)
N = 256
freq = np.fft.fftfreq(N)
fy, fx = np.meshgrid(freq, freq, indexing="ij")
color = 0.9*np.ones((3,3)) + 0.1*np.eye(3)

def metric(alpha, aperture):
    spectrum = (fx*fx+fy*fy+(1/64)**2)**(-alpha/2)
    spectrum *= (np.sinc(fx)*np.sinc(fy))**aperture
    cov = np.fft.ifft2(spectrum).real
    cov /= cov[0,0]
    dif = coords[:,None,:]-coords[None,:,:]
    return cov[dif[:,:,0]%N, dif[:,:,1]%N]

def project(C):
    # Constrained coefficient projection: preserve each input-channel DC sum.
    A = C[np.ix_(inside,inside)]
    B = C[np.ix_(inside,np.arange(15))]
    P = solve(A,B,assume_a="pos")
    t = solve(A,np.ones(9),assume_a="pos")
    P += np.outer(t/t.sum(), np.ones(15)-P.sum(axis=0))
    return P

def norms(v,C):
    return np.einsum("oci,cd,ij,odj->o",v,color,C,v)

flat = w.reshape(32,3,15)
print("Per-output RGB DC sums:")
print(np.round(w.sum(axis=(2,3)),3))
for alpha, aperture in [(2.0,0),(2.0,4),(2.4,4),(2.8,4),(3.0,0)]:
    C = metric(alpha,aperture)
    P = project(C)
    v = flat @ P.T
    E = norms(flat,C)
    Ep = norms(v,C[np.ix_(inside,inside)])
    expanded = np.zeros_like(flat)
    expanded[:,:,inside] = v
    err = norms(flat-expanded,C)
    print("\nalpha, aperture",alpha,aperture,
          "neighbor correlation", round(float(C[7,8]),4))
    print("source spectral norms:", np.round(np.sqrt(E),3))
    print("relative residual norms:", np.round(np.sqrt(err/E),3))
    print("energy-restoring factors:",np.round(np.sqrt(E/Ep),3))
    print("left outer middle-row projection:")
    print(np.round(P[:,5].reshape(3,3),3))
