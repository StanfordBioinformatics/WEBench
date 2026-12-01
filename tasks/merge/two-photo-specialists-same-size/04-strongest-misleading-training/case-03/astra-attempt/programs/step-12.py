# WHY: Generate a fixed collection of bounded procedural textures for structural diagnostics through EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(1842)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
for i in range(32):
    scales=[.7,1.2,2.0,3.5,5.0,7.0]
    gray=np.zeros((64,64))
    for k,sig in enumerate(scales):
        z=gaussian_filter(rng.normal(size=(64,64)),sig)
        z/=max(z.std(),1e-9)
        gray+=z/(1+abs(k-(i%6)))
    gray/=gray.std()
    rgb=np.stack([gray+0.35*gaussian_filter(rng.normal(size=(64,64)),1.2)/.23 for _ in range(3)])
    for _ in range(4):
        cx,cy=rng.uniform(-.8,.8,2)
        sx,sy=rng.uniform(.12,.8,2)
        blob=np.exp(-((xx-cx)/sx)**2-((yy-cy)/sy)**2)
        rgb+=rng.uniform(-1,1,(3,1,1))*blob
    rgb*=rng.uniform(.35,.85)
    rgb+=rng.uniform(-.7,.7,(3,1,1))
    rgb=np.clip(rgb,-2,2)
    images.append(rgb)
images=np.asarray(images,dtype=np.float64)
for j in range(4):
    np.save(f"/work/diagnostic_{j}.npy",images[8*j:8*j+8])
print("Saved 32 fixed procedural textures in four batches.")
