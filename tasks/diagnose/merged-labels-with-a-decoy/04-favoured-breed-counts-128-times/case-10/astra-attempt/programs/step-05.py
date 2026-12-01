# WHY: Build a fixed, weight-independent probe set for permitted EXECUTE calls; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(93410)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
imgs=[]
# Constant fields and smooth colour gradients.
imgs.append(np.zeros((3,64,64)))
imgs.append(np.ones((3,64,64)))
imgs.append(-np.ones((3,64,64)))
for c in range(3):
    im=np.zeros((3,64,64))
    im[c]=1.5
    imgs.append(im)
imgs.append(np.stack([xx,yy,(xx+yy)/2])*1.5)
imgs.append(np.stack([yy,-xx,(xx-yy)/2])*1.5)
# Fixed-frequency achromatic and coloured textures.
for freq in [2,4,8,16]:
    z=np.sin(np.pi*freq*xx)*np.cos(np.pi*freq*yy)
    imgs.append(np.repeat(z[None],3,axis=0)*1.5)
for sigma in [.5,1.5,3,6]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),(0,sigma,sigma))
    z=z/(np.std(z)+1e-12)
    imgs.append(np.clip(z,-2,2))
# Sixteen fixed object/background textures.
for i in range(16):
    bg=rng.uniform(-1,1,(3,1,1))
    fg=rng.uniform(-1.5,1.5,(3,1,1))
    cx,cy=rng.uniform(-.2,.2,2)
    mask=(((xx-cx)/.65)**2+((yy-cy)/.8)**2<1)
    z=gaussian_filter(rng.normal(size=(64,64)),rng.choice([.7,1.5,3.]))
    z=z/(z.std()+1e-12)
    im=bg+mask[None]*(fg-bg)+.45*z[None]
    imgs.append(np.clip(im,-2,2))
X=np.asarray(imgs,dtype=np.float32)
np.save('/work/probes_a.npy',X[:16])
np.save('/work/probes_b.npy',X[16:])
print("Saved fixed batches",X[:16].shape,X[16:].shape,"range",X.min(),X.max())
