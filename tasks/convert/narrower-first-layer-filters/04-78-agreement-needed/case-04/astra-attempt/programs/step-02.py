# WHY: Analyze kernel spectra, folded biases, and downstream weight norms only.
# These are weight-tensor calculations, not evaluations on images.
import numpy as np
from scipy.linalg import toeplitz
d = np.load("/work/source_weights.npz")
w, b = d["conv1_w"], d["conv1_b"]
dc = w.sum(axis=(2,3))
coef = np.linalg.lstsq(np.column_stack([np.ones(32), -dc]), b, rcond=None)[0]
print("Folded-bias constant / implied RGB mean:", coef)
print("Bias residual RMS:", np.sqrt(np.mean((b-np.column_stack([np.ones(32),-dc])@coef)**2)))
v2 = np.sum(d["conv2_w"]**2, axis=(0,2,3))
print("conv2 per-input norms:", np.round(np.sqrt(v2),4))
N = 256
f = 2*np.pi*np.fft.fftfreq(N)
yy, xx = np.meshgrid(f,f,indexing="ij")
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
Ccol = np.full((3,3),0.85); np.fill_diagonal(Ccol,1.)
wf = w.reshape(32,3,15)
def covariance(power, blur=0., scale=0.08):
    spec = (xx*xx + yy*yy + scale*scale)**(-power/2) * np.exp(-blur*(xx*xx+yy*yy))
    ac = np.fft.ifft2(spec).real
    ac /= ac[0,0]
    delta = pos[:,None]-pos[None,:]
    return ac[delta[:,:,0]%N,delta[:,:,1]%N]
for power in (1.8,2.0,2.2,2.4,2.6,2.8,3.0):
    C = covariance(power)
    energies = np.einsum("acp,cd,pq,adq->a",wf,Ccol,C,wf)
    print("Power",power,"corr1",round(C[7,8],4),
          "energy geometric mean",round(float(np.exp(np.log(energies).mean())),4),
          "log-energy std",round(float(np.log(energies).std()),4))
    print(" energies",np.round(energies,3))
print("RGB DC Gram:\n", dc.T@dc)
print("Total RGB Gram:\n",np.einsum("ocuv,oduv->cd",w,w))
