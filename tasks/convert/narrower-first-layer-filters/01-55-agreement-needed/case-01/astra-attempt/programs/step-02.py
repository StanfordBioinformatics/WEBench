# WHY: Compare analytic spatial priors and weight-space projections, using only
# supplied weights and declared frequency metrics—not images or network behavior.
import numpy as np
from scipy.linalg import solve
S = np.load("/work/source_weights.npz")
w = S["conv1_w"]
lum = w.sum(axis=1) / np.sqrt(3)
chrom = np.sum(w*w, axis=(1,2,3)) - np.sum(lum*lum, axis=(1,2))
down = np.sqrt(np.sum(S["conv2_w"]**2, axis=(0,2,3)))
print("filter: luminance norm, chromatic norm, next-layer input-weight norm")
for i in range(32):
    print(i, round(np.linalg.norm(lum[i]),3), round(np.sqrt(chrom[i]),3), round(down[i],3))

coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.where(np.abs(coords[:,1]) <= 1)[0]
N = 512
f = 2*np.pi*np.fft.fftfreq(N)
r2 = f[:,None]**2 + f[None,:]**2
for alpha, blur in [(2.,0.), (2.2,0.), (2.2,.4), (2.5,.4), (2.8,.5)]:
    psd = (r2 + .1**2)**(-alpha/2) * np.exp(-blur**2*r2)
    corr = np.fft.ifft2(psd).real
    corr /= corr[0,0]
    delta = coords[:,None,:] - coords[None,:,:]
    C = corr[delta[:,:,0] % N, delta[:,:,1] % N]
    A, B = C[np.ix_(idx,idx)], C[np.ix_(idx,np.arange(15))]
    P = solve(A, B, assume_a="pos")       # 9-by-15 weight projection
    # Exact preservation of the sum of each spatial kernel.
    q = solve(A, np.ones(9), assume_a="pos")
    q /= q.sum()
    P += q[:,None] * (1 - P.sum(axis=0))[None,:]
    v = w.reshape(96,15)
    u = v @ P.T
    e_src = np.einsum("bi,ij,bj->b",v,C,v).reshape(32,3).sum(axis=1)
    e_dst = np.einsum("bi,ij,bj->b",u,A,u).reshape(32,3).sum(axis=1)
    gain = np.sqrt(e_src/e_dst)
    print("\nalpha, blur:",alpha,blur)
    print("correlation at (0,1), (0,2), (1,1):",corr[0,1],corr[0,2],corr[1,1])
    print("Transfer of outer middle-row tap into 3x3:\n",np.round(P[:,5].reshape(3,3),4))
    print("Spectral energy restoration gains:",np.round(gain,3))
