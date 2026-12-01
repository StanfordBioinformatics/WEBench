# WHY: Compare fixed spatial-frequency metrics using kernel norms only.
# The norm spread is a diagnostic motivated by the folded first-layer batch normalization.
import numpy as np
from scipy.fft import ifft2
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
xy = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy = xy[:,None,0] - xy[None,:,0]
dx = xy[:,None,1] - xy[None,:,1]
N = 512
f = np.fft.fftfreq(N)
r2 = f[:,None]**2 + f[None,:]**2
def metric(alpha):
    power = (r2 + (1/64)**2)**(-alpha/2)
    cov = ifft2(power).real
    cov /= cov[0,0]
    return cov[dy % N, dx % N], cov
flat = w.reshape(32,3,15)
lum = flat.sum(axis=1)/np.sqrt(3)
chroma = flat - lum[:,None,:]/np.sqrt(3)
outnorm = np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
print("conv2 input-channel norms:", np.round(outnorm,3))
results=[]
for alpha in [1.8,2.0,2.2,2.4,2.6,2.8]:
    C, cov = metric(alpha)
    el = np.einsum("oi,ij,oj->o",lum,C,lum)
    ec = np.einsum("oci,ij,ocj->o",chroma,C,chroma)
    for rho in [0.80,0.85,0.90,0.94,0.97]:
        energy = (1+2*rho)*el+(1-rho)*ec
        norms = np.sqrt(energy)
        spread=np.std(np.log(norms))
        results.append((spread,alpha,rho,norms))
    print(f"alpha={alpha:.1f}, spatial correlations: dx1={cov[0,1]:.4f}, dx2={cov[0,2]:.4f}, diagonal={cov[1,1]:.4f}")
print("Smallest kernel log-norm spreads:")
for spread,alpha,rho,norms in sorted(results,key=lambda t:t[0])[:8]:
    print(f"alpha={alpha:.1f}, rho={rho:.2f}, log-spread={spread:.4f}, median norm={np.median(norms):.4f}")
for alpha,rho in [(2.2,.90),(2.4,.90),(2.6,.90)]:
    row=next(t for t in results if t[1]==alpha and t[2]==rho)
    print(f"alpha={alpha}, rho={rho}, norms:",np.round(row[3],3))
