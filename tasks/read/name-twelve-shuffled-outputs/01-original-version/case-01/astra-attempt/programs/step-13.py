# WHY: Compare intrinsic spatial-frequency and color-opponency descriptors of first-layer weights with class weight-alignment profiles.
import numpy as np
A=np.load("/work/channel_profiles.npz")["ensemble"]
w=W["conv1_w"]
g=w.sum(axis=1)
spec=np.abs(np.fft.fft2(g,s=(32,32)))**2
fy=np.fft.fftfreq(32)[:,None];fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fx*fx+fy*fy)
features={}
features["gray_DC"]=g.sum(axis=(1,2))**2/np.maximum(15*(g*g).sum(axis=(1,2)),1e-12)
features["fine_gray"]=(spec*(rad>.32)).sum(axis=(1,2))/spec.sum(axis=(1,2))
features["coarse_gray"]=(spec*(rad<.16)).sum(axis=(1,2))/spec.sum(axis=(1,2))
features["vertical_edge"]=(spec*(abs(fx)>1.5*abs(fy))).sum(axis=(1,2))/spec.sum(axis=(1,2))
features["horizontal_edge"]=(spec*(abs(fy)>1.5*abs(fx))).sum(axis=(1,2))/spec.sum(axis=(1,2))
features["gray_fraction"]=(g*g).sum(axis=(1,2))/(3*(w*w).sum(axis=(1,2,3)))
features["DC_strength"]=np.linalg.norm(w.sum(axis=(2,3)),axis=1)/np.sqrt(15)/np.linalg.norm(w.reshape(32,-1),axis=1)
print("Per filter:")
for k in range(32):
    print(k,*[round(float(v[k]),3) for v in features.values()])
print("Column names",list(features))
D=np.stack(list(features.values()),axis=1)
D=(D-D.mean(axis=0))/D.std(axis=0)
scores=A@D
scores=(scores-scores.mean(axis=0))/scores.std(axis=0)
print("Weight-alignment descriptor scores:")
for i in range(12):print(i,scores[i].round(2))
np.savez("/work/frequency_descriptors.npz",features=D,scores=scores)
