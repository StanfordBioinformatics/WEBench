# WHY: Measure spatial-frequency and orientation properties of conv1 weights and their class-weight associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=np.asarray(W["conv1_w"])
L=K.sum(axis=1)
print("High-norm and commonly selected luminance kernels:")
for i in (3,5,15,16,17,21,22,23,27,29):
    print("channel",i,"\n",L[i])
# Spectrum of weight kernels only.
F=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
E=(abs(F)**2).sum(axis=1)
yy,xx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
r=np.sqrt(xx*xx+yy*yy)
masks=[r<.12,(r>=.12)&(r<.25),(r>=.25)&(r<.4),r>=.4,
       (abs(xx)>2*abs(yy))&(r>.12),(abs(yy)>2*abs(xx))&(r>.12)]
P=np.stack([E[:,m].sum(axis=1) for m in masks],axis=1)
P/=np.maximum(E.sum(axis=(1,2))[:,None],1e-20)
print("Channel spectral fractions: low, midlow, midhigh, high, x-dominant, y-dominant:\n",P)
for file,key in (
    ("/work/path_summaries.npz","positive_normalized"),
    ("/work/bias_scaled_paths.npz","positive_0.5"),
    ("/work/rectified_weight_directions.npz","centered_False"),
):
    D=np.load(file)[key]
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-20)
    print("\n",key,"class spectral coefficients:\n",D@P)
