# WHY: Analyze kernel coefficients and spatial moments only; no images or network evaluations.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
b=D["conv1_b"]
lum=w.sum(axis=1)/np.sqrt(3)
col=w.sum(axis=(2,3))
xx=np.arange(-2,3)[None,None,None,:]
yy=np.arange(-1,2)[None,None,:,None]
dx=(w*xx).sum(axis=(2,3))
dy=(w*yy).sum(axis=(2,3))
print("channel: RGB DC; RGB dx; RGB dy; luminance weight energy fraction")
for i in range(32):
    print(i, np.round(col[i],3), np.round(dx[i],3), np.round(dy[i],3),
          round(float(np.sum(lum[i]**2)/np.sum(w[i]**2)),3))
print("\nLuminance kernels:")
for i in range(32):
    print(i, "bias",round(float(b[i]),3))
    print(np.round(lum[i],3))
print("\nRGB kernels of large-norm channels:")
for i in [8,23]:
    print(i, np.round(w[i],3))
print("\nConv2 input channel weight norms:")
print(np.round(np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3))),3))
