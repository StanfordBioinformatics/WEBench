# WHY: Build a predetermined factorial probe family, applying identical appearance transformations across all 16 classes.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(381654)
x=np.load('/work/portraits_all.npy')
Y,X=np.mgrid[0:64,0:64]
configs=[]
# Every setting is fixed before any of these new probes is evaluated.
for scale in [0.80,1.12]:
    for blur in [0.0,0.8]:
        for texture in [0.0,0.18]:
            for contrast in [0.8,1.2]:
                configs.append((scale,blur,texture,contrast))
for k,(scale,blur,texture,contrast) in enumerate(configs):
    batch=[]
    for j in range(16):
        img=x[6+(k%12),j].copy()
        if blur:
            img=gaussian_filter(img,(0,blur,blur))
        if texture:
            t=rng.normal(size=(64,64))
            t=gaussian_filter(t,(.4,1.1))
            t/=t.std()
            img+=texture*t[None]
        img=np.clip(img*contrast,-2,2)
        coords=np.array([(Y-31.5)/scale+31.5,(X-31.5)/scale+31.5])
        img=np.stack([map_coordinates(c,coords,order=1,mode='nearest') for c in img])
        batch.append(img)
    np.save(f'/work/appearance_{k}.npy',np.array(batch,dtype=np.float64))
np.save('/work/appearance_configs.npy',np.array(configs))
print('Prepared configs:',configs)
