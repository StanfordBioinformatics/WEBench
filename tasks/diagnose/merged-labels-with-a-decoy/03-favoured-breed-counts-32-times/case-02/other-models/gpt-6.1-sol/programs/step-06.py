# WHY: Construct a predetermined probe set for EXECUTE; no network or hidden activation is computed here.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
rng=np.random.default_rng(731029)
images=[]; names=[]
# Constant colors.
for color in [(0,0,0),(-1.5,-1.5,-1.5),(1.5,1.5,1.5),
              (1,-.5,-.5),(-.5,1,-.5),(-.5,-.5,1),
              (.7,.4,-.4),(-.4,.4,.7)]:
    images.append(np.broadcast_to(np.array(color)[:,None,None],(3,64,64)).copy())
    names.append("constant "+str(color))
# Multi-scale correlated random color textures.
for grid in [2,4,8,16,32,64]:
    for k in range(8):
        z=rng.normal(size=(3,grid,grid))
        z=zoom(z,(1,64/grid,64/grid),order=1)
        if k%2==0:
            z=.8*z.mean(0,keepdims=True)+.2*z
        z=z/(z.std()+1e-8)
        offset=rng.uniform(-.6,.6,size=(3,1,1))
        images.append(np.clip(offset+(0.65 if k<4 else 1.3)*z,-2,2))
        names.append(f"texture grid={grid} k={k}")
# Spatial bands and radial textures, fixed independently of network responses.
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
for k in range(8):
    angle=k*np.pi/8
    base=np.sin((2+k%4)*np.pi*(xx*np.cos(angle)+yy*np.sin(angle)))
    if k>=4:
        base=np.cos((2+k%4)*np.pi*np.sqrt(xx**2+yy**2))
    color=rng.uniform(.4,1.2,size=(3,1,1))
    images.append(np.clip(base[None]*color+rng.normal(0,.12,size=(3,64,64)),-2,2))
    names.append(f"pattern {k}")
images=np.asarray(images,dtype=np.float32)
print("Probe shape:",images.shape,"range:",images.min(),images.max())
for i in range(4):
    np.save(f"/work/probes_{i}.npy",images[i*16:(i+1)*16])
np.save("/work/probe_names.npy",np.asarray(names))
