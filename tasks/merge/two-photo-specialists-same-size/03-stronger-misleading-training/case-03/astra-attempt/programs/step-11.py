# WHY: Create fixed multiscale texture probes for structural diagnostics, not training or fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(7709)
ims=[]
for i in range(8):
    x=np.zeros((3,64,64))
    for sigma,amp in [(0,0.08),(0.7,0.18),(2,0.30),(5,0.45),(12,0.55)]:
        z=gaussian_filter(rng.normal(size=(3,64,64)),(0,sigma,sigma))
        z/=z.std(axis=(1,2),keepdims=True)+1e-12
        x+=amp*z
    luminance=x.mean(0,keepdims=True)
    x=.6*luminance+.4*x
    x+=rng.uniform(-.55,.55,(3,1,1))
    if i%2:
        yy,xx=np.mgrid[:64,:64]
        for j in range(20):
            cx,cy=rng.uniform(0,64,2); r=rng.uniform(2,20)
            mask=(xx-cx)**2+(yy-cy)**2<r*r
            color=rng.uniform(-1.5,1.5,(3,1))
            x[:,mask]=.5*x[:,mask]+.5*color
    ims.append(np.clip(x,-2,2))
ims=np.array(ims,dtype=np.float64)
np.save("/work/textures.npy",ims)
print(ims.shape,ims.min(),ims.max())
