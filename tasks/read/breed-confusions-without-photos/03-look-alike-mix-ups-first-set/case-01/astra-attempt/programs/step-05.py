# WHY: Summarize filter color and texture structure without applying filters to any input.
import numpy as np
A=np.load("/work/weights_copy.npz")
K=A["conv1_w"]
print("Selected first-layer luminance kernels (channel sum):")
for k in [0,1,2,5,10,11,12,18,20,21,22,23,24,28,29,30]:
    print(k, np.round(K[k].sum(0),2))
# Fourier power and spatial moments are properties of the filters alone.
L=K.sum(1)
Z=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
P=np.abs(Z)**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
rr=np.sqrt(fx**2+fy**2)
tot=P.sum((1,2,3))
features=np.stack([
    P[:,:,rr<.12].sum((1,2))/tot,
    P[:,:,((rr>=.12)&(rr<.3))].sum((1,2))/tot,
    P[:,:,rr>=.3].sum((1,2))/tot,
    np.sum(K.sum(1)**2,axis=(1,2))/(3*np.sum(K*K,axis=(1,2,3))),
    np.sum(P*(fx*fx-fy*fy),axis=(1,2,3))/tot,
],axis=1)
print("filter spectral descriptors low/mid/high/achromatic/horizontal-minus-vertical:")
print(np.round(features,3))
Dfile=np.load("/work/weight_contractions.npz")
for mode in ["signed_plain","signed_double_center","positive_double_center","signed_ridge1"]:
    D=Dfile[mode]
    print("\n",mode)
    for q in [[0,3,5,6],[1,2,4,7]]:
        d=D[q]-D[q].mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        print(q,np.round(d@features,3))
np.savez("/work/filter_features.npz", features=features)
