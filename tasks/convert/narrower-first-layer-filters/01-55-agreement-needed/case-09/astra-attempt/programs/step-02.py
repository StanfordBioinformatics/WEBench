# WHY: Measure weight-only colour, frequency, and downstream-channel structure.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
v = z["conv2_w"]
rgb_basis = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
rgb_basis /= np.linalg.norm(rgb_basis, axis=1, keepdims=True)
wc = np.einsum("ac,ocuv->oauv", rgb_basis, w)
N = 128
freq = np.fft.fftfreq(N)*2*np.pi
fy, fx = np.meshgrid(freq, freq, indexing="ij")
radius = np.sqrt(fx*fx+fy*fy)
F = np.fft.fft2(wc, s=(N,N), axes=(-2,-1))
bands = [(0,.25),(.25,.5),(.5,1),(1,2),(2,4.5)]
print("i | RGB DC | luminance/opponent energies | conv2 incoming norm | radial spectral means")
for i in range(32):
    bandenergy = [np.mean(np.abs(F[i,0,(radius>=a)&(radius<bb)])**2) for a,bb in bands]
    print(i, np.round(w[i].sum(axis=(1,2)),3),
          np.round(np.sum(wc[i]**2, axis=(1,2)),3),
          round(float(np.linalg.norm(v[:,i])),3),
          np.round(bandenergy,3))
print("Median absolute biases in each conv:")
for k in range(1,7):
    print(k, np.quantile(z[f"conv{k}_b"], [0,.25,.5,.75,1]))
