# WHY: Analyze camera conditioning and convolution-weight spectra, without evaluating any network on inputs.
import numpy as np
D=np.load("/work/source_weights.npz")
K=D["conv1_w"]
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]
h=D["cam_blur"]
print("A =",A)
print("A row sums",A.sum(1))
print("A singular values",np.linalg.svd(A,compute_uv=False))
print("linearized inverse",np.linalg.inv(np.diag(gamma)@A))
print("blur variance", np.sum(h*np.arange(-5,6)**2))
print("blur frequency response",[(round(f,3),round(float(np.sum(h*np.cos(np.arange(-5,6)*f))),5)) for f in np.linspace(0,np.pi,9)])
print("conv1 singular values",np.linalg.svd(K.reshape(32,-1),compute_uv=False))
print("conv1 norms by spatial tap:\n",np.sqrt(np.sum(K*K,axis=(0,1))))
print("conv1 sum over channels:\n",np.round(K.sum(1),3))
print("conv1 bias",D["conv1_b"])
print("sensor noise variance at mid-grey", D["cam_noise"][0]**2+.5*D["cam_noise"][1]**2)
# Fourier summaries of stored weights (not activations).
F=np.fft.fft2(K,s=(64,64),axes=(-2,-1))
fy=np.fft.fftfreq(64)*2*np.pi
r=np.sqrt(fy[:,None]**2+fy[None,:]**2)
P=np.sum(abs(F)**2,axis=(0,1))
for lo,hi in zip([0,.4,.8,1.2,1.8,2.5],[.4,.8,1.2,1.8,2.5,4.5]):
    sel=(r>=lo)&(r<hi)
    print("weight spectral energy",lo,hi,float(P[sel].sum()/P.sum()))
