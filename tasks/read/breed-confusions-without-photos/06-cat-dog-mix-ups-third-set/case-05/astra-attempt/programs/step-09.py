# WHY: Characterize learned filters by spectral and color descriptors, then project class weight directions onto those descriptors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
K=np.asarray(W["conv1_w"])
for c in [0,2,11,14,20,21,23,26,29,31]:
    print("channel",c,"luminance filter\n",K[c].mean(0))
F=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
fy=np.fft.fftfreq(32)[:,None];fx=np.fft.fftfreq(32)[None,:]
r=np.sqrt(fy*fy+fx*fx)
L=F.mean(1)
power=abs(L)**2
energy=power.sum((1,2))
spec=np.column_stack([
    (power*(r<.15)).sum((1,2))/energy,
    (power*((r>=.15)&(r<.3))).sum((1,2))/energy,
    (power*(r>=.3)).sum((1,2))/energy,
    (power*(abs(fx)>abs(fy))).sum((1,2))/energy,
    (power*(abs(fy)>abs(fx))).sum((1,2))/energy,
    (power*(fx*fy>0)).sum((1,2))/energy,
    np.sqrt(energy),
    np.linalg.norm(K.sum((2,3)),axis=1),
])
print("spectral descriptors: low mid high horizontal_freq vertical_freq diagonal luma_energy DCnorm\n",spec)
E=(spec-spec.mean(0))/(spec.std(0)+1e-12)
P=np.load("/work/channel_projections.npz")
for key in ["signed","centered","svd_flat","posback_centered"]:
    D=P[key];D=D-D.mean(0)
    print(key,"\n",D@E/np.linalg.norm(D,axis=1,keepdims=True))
np.savez("/work/spectral_descriptors.npz",spec=spec)
