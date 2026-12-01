# WHY: Create an independent fixed diagnostic set of synthetic textures and geometric scenes, without evaluating networks.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(18047)
yy,xx=np.mgrid[:64,:64]
imgs=[]
for i in range(8):
    z=np.zeros((3,64,64))
    scales=(.6,1.4,3.5,9.0)
    for j,sc in enumerate(scales):
        v=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sc,sc))
        v/=max(np.std(v),1e-8)
        z+=v*rng.uniform(.15,.6)*(1+.25*j)
    z=z/(np.std(z)+1e-8)*rng.uniform(.5,1.1)
    z+=rng.uniform(-.5,.5,(3,1,1))
    imgs.append(np.clip(z,-2,2))
for i in range(8):
    z=np.broadcast_to(rng.uniform(-1,1,(3,1,1)),(3,64,64)).copy()
    for j in range(12):
        cx,cy=rng.uniform(0,64,2)
        sx,sy=rng.uniform(3,23,2)
        angle=rng.uniform(0,2*np.pi)
        dx=(xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle)
        dy=-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle)
        r=(dx/sx)**2+(dy/sy)**2
        mask=np.clip((1-r)*rng.uniform(2,8),0,1)
        col=rng.uniform(-1.8,1.8,(3,1,1))
        z=z*(1-mask)+col*mask
    tex=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,.6,.6))
    z+=tex*rng.uniform(.05,.4)
    imgs.append(np.clip(z,-2,2))
imgs=np.asarray(imgs,dtype=np.float64)
np.save("/work/probes2.npy",imgs)
np.save("/work/probes2a.npy",imgs[:8])
np.save("/work/probes2b.npy",imgs[8:])
print("Saved independent probes",imgs.shape,"range",imgs.min(),imgs.max())
