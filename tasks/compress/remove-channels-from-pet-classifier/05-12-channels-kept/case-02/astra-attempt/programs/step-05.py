# WHY: Create eight diagnostic images for EXECUTE; no network is evaluated here, and the candidate is not changed.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(20260308)
images=[]
for i,sigma in enumerate([0.0,1.0,2.0,4.0,8.0,12.0,3.0,6.0]):
    raw=rng.normal(size=(3,64,64))
    if sigma:
        raw=gaussian_filter(raw,sigma=(0,sigma,sigma),mode="reflect")
    raw=raw/(np.std(raw,axis=(1,2),keepdims=True)+1e-12)
    luminance=raw.mean(axis=0,keepdims=True)
    raw=0.7*luminance+0.3*raw
    tint=rng.uniform(-0.45,0.45,size=(3,1,1))
    image=np.clip(raw*1.15+tint,-2,2)
    images.append(image)
images=np.asarray(images,dtype=np.float32)
np.save("/work/diagnostic_inputs.npy",images)
print("Saved",images.shape,"range",float(images.min()),float(images.max()))
