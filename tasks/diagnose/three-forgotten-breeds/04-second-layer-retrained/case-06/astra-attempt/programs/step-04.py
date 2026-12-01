# WHY: Construct a fixed, output-independent bank of naturalistic multiscale texture probes.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(18041)
imgs=[]
for i in range(128):
    luminance=np.zeros((64,64))
    for scale,amp in [(0.5,.08),(1,.10),(2,.16),(4,.22),(8,.28),(16,.25)]:
        z=gaussian_filter(rng.normal(size=(64,64)),scale)
        luminance+=amp*z/(z.std()+1e-9)
    rgb=np.repeat(luminance[None],3,axis=0)
    for c in range(3):
        z=gaussian_filter(rng.normal(size=(64,64)),rng.choice([2,4,8,12]))
        rgb[c]+=.15*z/(z.std()+1e-9)
    tint=rng.normal(0,.25,size=(3,1,1))
    contrast=rng.uniform(.4,1.3)
    rgb=np.clip(contrast*rgb+tint+rng.uniform(-.6,.6),-2,2)
    imgs.append(rgb)
imgs=np.array(imgs,dtype=np.float32)
np.save('/work/textures.npy',imgs)
for i in range(8): np.save(f'/work/textures_{i}.npy',imgs[i*16:(i+1)*16])
print("Saved",imgs.shape,"fixed texture probes in eight batches.")
