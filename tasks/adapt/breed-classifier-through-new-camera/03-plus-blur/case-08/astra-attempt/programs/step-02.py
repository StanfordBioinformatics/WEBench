# WHY: Analyze only kernel geometry and blur spectra; no images or network activations are computed.
import numpy as np
w=np.asarray(W["conv1_w"])
b=np.asarray(W["cam_blur"])
offset=np.arange(-5,6)
print("blur variance",np.sum(b*offset**2))
print("blur frequency response")
for omega in (0,np.pi/8,np.pi/4,3*np.pi/8,np.pi/2,3*np.pi/4,np.pi):
    print(omega,float(np.sum(b*np.cos(offset*omega))))
print("conv1 RGB DC sums, bias, kernel norm")
for j in range(32):
    print(j,np.round(w[j].sum((1,2)),4),float(W["conv1_b"][j]),round(np.linalg.norm(w[j]),4))
# Luminance and chromatic spatial components for inspection.
print("conv1 luminance kernels")
for j in range(32):
    print(j,np.round(w[j].sum(0),3))
print("spatial weight singular values",np.linalg.svd(w.reshape(-1,15),compute_uv=False))
print("conv1 channel covariance",np.einsum("ochw,odhw->cd",w,w))
