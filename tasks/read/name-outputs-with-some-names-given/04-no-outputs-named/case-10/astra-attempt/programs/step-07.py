# WHY: Quantify spectral and spatial properties of weight-derived templates to distinguish coat and shape cues.
import numpy as np
from scipy.ndimage import gaussian_filter
W=np.load("/work/weights.npz")
B=np.load("/work/spatial_backprojections.npz")
P=np.load("/work/channel_backprojections.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
K=W["conv1_w"]
Z=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fx*fx+fy*fy)
power=np.abs(Z)**2
lum=np.abs(Z.sum(1))**2/3
descs=np.stack([
    power[:,:,(rad<.15)].sum((1,2))/power.sum((1,2,3)),
    power[:,:,(rad>.35)].sum((1,2))/power.sum((1,2,3)),
    lum.sum((1,2))/power.sum((1,2,3)),
    (power*(fx*fx)[None,None]).sum((1,2,3))/power.sum((1,2,3)),
    (power*(fy*fy)[None,None]).sum((1,2,3))/power.sum((1,2,3)),
],axis=1)
print("conv1 descriptors [low freq, high freq, luminance fraction, x freq^2, y freq^2]")
print(descs)
for mode in ["relu","normalised_relu","positive_weights","signed"]:
    T=P[mode]
    if mode=="signed": T=T-T.mean(0)
    else: T=T/(T.sum(1,keepdims=True)+1e-12)
    print("\nclass descriptors",mode,"\n",T@descs)
for layer in [4,3,2,1]:
    T=B[f"rectified_layer{layer}"]
    T=np.maximum(T,0)
    E=(T*T).sum(1)
    yy,xx=np.meshgrid(np.arange(E.shape[1]),np.arange(E.shape[2]),indexing="ij")
    sums=E.sum((1,2))
    cy=(E*yy).sum((1,2))/sums; cx=(E*xx).sum((1,2))/sums
    vy=(E*(yy[None]-cy[:,None,None])**2).sum((1,2))/sums
    vx=(E*(xx[None]-cx[:,None,None])**2).sum((1,2))/sums
    print("\nlayer",layer,"[center-y, center-x, height sd, width sd, width/height]")
    print(np.stack([cy,cx,vy**.5,vx**.5,(vx/vy)**.5],1))
print("\nFirst-layer reverse-direction totals, rectified spatial method:")
T=np.maximum(B["rectified_layer1"],0).sum((2,3))
T/=T.sum(1,keepdims=True)
print(T)
