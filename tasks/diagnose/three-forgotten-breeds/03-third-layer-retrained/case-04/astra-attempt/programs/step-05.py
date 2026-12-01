# WHY: Build fixed synthetic texture probes, independent of network responses, for authorized EXECUTE calls.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(71301)
imgs=[]; meta=[]
yy,xx=np.mgrid[:64,:64]
for scale in (0.0,0.7,1.5,3.0):
    for j in range(16):
        rgb=rng.normal(size=(3,64,64))
        common=rng.normal(size=(64,64))
        if scale:
            rgb=gaussian_filter(rgb,(0,scale,scale))
            common=gaussian_filter(common,scale)
        rgb=rgb/rgb.std()
        common=common/common.std()
        mix=.8*common[None]+.2*rgb
        mix=mix/mix.std()
        contrast=(.4,.8,1.2,1.6)[j%4]
        offset=(-.7,-.2,.2,.7)[j//4]
        color=rng.normal(0,.2,(3,1,1))
        im=np.clip(mix*contrast+offset+color,-2,2).astype(np.float32)
        imgs.append(im);meta.append([scale,contrast,offset])
X=np.array(imgs)
np.save('/work/textures.npy',X)
np.save('/work/texture_meta.npy',np.array(meta))
for b in range(4):np.save(f'/work/textures_{b}.npy',X[16*b:16*(b+1)])
print('Saved',X.shape,'range',X.min(),X.max())
