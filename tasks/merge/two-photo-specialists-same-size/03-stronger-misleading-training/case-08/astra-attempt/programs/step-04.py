# WHY: Create fixed, non-optimized synthetic probes for EXECUTE diagnostics of activation regimes.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(7001)
images=[]
images.append(np.zeros((3,64,64)))
images.append(np.full((3,64,64),-1.5))
images.append(np.full((3,64,64),1.5))
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images.append(np.stack([1.5*xx,1.5*yy,0.75*(xx+yy)]))
for sigma in [0.,0.6,1.2,2.4,4.,8.,12.,20.]:
    for contrast in [0.55,1.1]:
        common=gaussian_filter(rng.standard_normal((64,64)),sigma)
        common/=common.std()
        rgb=[]
        for c in range(3):
            noise=gaussian_filter(rng.standard_normal((64,64)),sigma)
            noise/=noise.std()
            rgb.append(np.clip(contrast*(0.85*common+0.35*noise)+rng.uniform(-.4,.4),-2,2))
        images.append(np.stack(rgb))
for i in range(4):
    a=np.zeros((3,64,64))
    for j in range(15):
        x0,y0=rng.uniform(-1,1,2)
        s=rng.uniform(.03,.45)
        blob=np.exp(-((xx-x0)**2+(yy-y0)**2)/(2*s*s))
        a+=rng.uniform(-1,1,(3,1,1))*blob
    images.append(np.clip(a*1.5,-2,2))
images=np.stack(images).astype(np.float32)
np.save("/work/probes.npy",images)
for i in range(3):
    np.save(f"/work/probes{i}.npy",images[8*i:8*i+8])
print("Saved",images.shape,"range",images.min(),images.max())
