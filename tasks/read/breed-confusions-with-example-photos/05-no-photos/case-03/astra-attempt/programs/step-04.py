# WHY: Construct a fixed factorial set of synthetic diagnostic inputs, without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
rng=np.random.default_rng(74219)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
palettes=np.array([
    [0.62,0.34,0.19], # copper
    [0.69,0.53,0.31], # gold
    [0.53,0.55,0.57], # cool gray
    [0.51,0.47,0.42], # warm gray
    [0.83,0.77,0.65], # cream
    [0.30,0.23,0.18], # dark brown
    [0.66,0.66,0.66], # neutral gray
    [0.82,0.81,0.78], # off-white
])
pnames=["copper","gold","cool_gray","warm_gray","cream","dark_brown","neutral_gray","off_white"]
tnames=["smooth","coarse_mottle","fine_mottle","spots","stripes","vertical_fibers","radial_fibers","large_patches"]
images=[]; meta=[]
for rep in range(2):
    low=gaussian_filter(rng.normal(size=(64,64)),5)
    low/=low.std()
    fine=gaussian_filter(rng.normal(size=(64,64)),.65)
    fine/=fine.std()
    mid=gaussian_filter(rng.normal(size=(64,64)),1.8)
    mid/=mid.std()
    fibers=gaussian_filter(rng.normal(size=(64,64)),(4.5,.55))
    fibers/=fibers.std()
    theta=np.arctan2(yy+.1,xx)
    radial=np.sin(31*theta+1.4*low)
    spots=(mid>.5).astype(float)
    spots=gaussian_filter(spots,.6)
    stripes=np.sin(24*xx+3*np.sin(5*yy)+.4*low)
    patch=gaussian_filter((low>.2).astype(float),1)
    textures=[
        .045*low+.018*fine,
        .13*low+.035*fine,
        .13*fine+.035*low,
        -.36*spots+.035*fine+.04*low,
        .15*stripes+.035*fine+.035*low,
        .14*fibers+.045*low,
        .12*radial+.045*low+.03*fine,
        -.52*patch+.035*fine+.04*low,
    ]
    # Same neutral oval and background for all palette/texture conditions.
    radius=(xx/.74)**2+((yy+.03)/.88)**2
    mask=1/(1+np.exp(np.clip((radius-1)*20,-40,40)))
    bgnoise=gaussian_filter(rng.normal(size=(64,64)),3)
    bgnoise/=bgnoise.std()
    bg=np.array([.40,.43,.38])[None,None,:]+.055*bgnoise[:,:,None]
    shade=.08*np.exp(-((xx+.25)**2+(yy+.32)**2)/.7)-.055*yy
    for pi,p in enumerate(palettes):
        for ti,t in enumerate(textures):
            obj=p[None,None,:]+(t+shade)[:,:,None]
            im=np.clip(mask[:,:,None]*obj+(1-mask[:,:,None])*bg,0,1)
            images.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
            meta.append((rep,pi,ti))
images=np.stack(images)
np.save("/work/diagnostic_inputs.npy",images.reshape(len(images),-1))
np.savez("/work/diagnostic_meta.npz",meta=np.array(meta),palettes=palettes,
         palette_names=np.array(pnames),texture_names=np.array(tnames))
for i in range(0,len(images),16):
    np.save(f"/work/diagnostic_{i//16:02d}.npy",images[i:i+16].reshape(-1,12288))
print("Prepared",len(images),"fixed inputs in",len(images)//16,"batches.")
print("Batch order: repetition, palette, texture; eight textures per palette.")
