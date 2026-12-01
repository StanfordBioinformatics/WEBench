# WHY: Generate bounded synthetic diagnostic inputs; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(731)
imgs = [np.zeros((3,64,64)), np.full((3,64,64),-2.0), np.full((3,64,64),2.0)]
imgs.append(rng.uniform(-2,2,(3,64,64)))
for scale in (1.0,2.5,6.0):
    z = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,scale,scale))
    z = z / np.std(z) * .85
    imgs.append(np.clip(z,-2,2))
yy,xx=np.mgrid[:64,:64]
img=np.stack([np.sin(xx/4),np.cos(yy/6),np.sin((xx+yy)/8)])
imgs.append(img)
np.save("/work/probes.npy", np.asarray(imgs,dtype=np.float64))
print("Saved",np.asarray(imgs).shape)
