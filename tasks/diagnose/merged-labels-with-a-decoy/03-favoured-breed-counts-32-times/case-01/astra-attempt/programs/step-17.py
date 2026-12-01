# WHY: Build an independent, fixed cross-product of geometric probes for EXECUTE; no outputs are read and no network or optimizer is run.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(161803)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
palettes=[np.array([.22,.23,.24]),np.array([.49,.51,.53]),
          np.array([.84,.81,.73]),np.array([.67,.49,.35])]
images=[]
for shape in range(4):
    for palette in palettes:
        for texture in range(4):
            # Background and rounded foreground, with independent fixed variations.
            bg=np.array([.39,.45,.35])[:,None,None]+.055*gaussian_filter(rng.normal(size=(3,64,64)),(0,2,2))
            width=[.59,.71,.55,.68][shape]
            height=[.64,.59,.77,.72][shape]
            head=np.exp(-(((xx/width)**2+((yy-.02)/height)**2)**4)*.7)
            # Two triangular or drooping side shapes.
            if shape<2:
                left=(yy<-.32)&(yy>-.88)&(np.abs(xx+.43)<(.88+yy)*.40)
                right=(yy<-.32)&(yy>-.88)&(np.abs(xx-.43)<(.88+yy)*.40)
                ears=gaussian_filter((left|right).astype(float),.65)
            else:
                ears=np.exp(-(((xx-.57)/.20)**2+((yy-.01)/.55)**2)*2)
                ears+=np.exp(-(((xx+.57)/.20)**2+((yy-.01)/.55)**2)*2)
            silhouette=np.clip(np.maximum(head,ears),0,1)
            noise=gaussian_filter(rng.normal(size=(64,64)),[.45,1.2,.6,1.8][texture])
            noise/=noise.std()+1e-8
            fg=palette[:,None,None]+(.055 if texture==0 else .10)*noise[None]
            if texture==1:
                fg+=.055*np.sin(36*xx+6*np.sin(7*yy))[None]
            if texture==2:
                mask=np.exp(-((xx/.40)**2+((yy+.01)/.42)**2)*1.5)
                fg*=1-.72*mask[None]
            if texture==3:
                patch=np.exp(-(((xx+.24)/.34)**2+((yy+.12)/.43)**2)*2)
                fg*=1-.67*patch[None]
            # Generic paired eyes and muzzle, shared across all color/texture choices.
            ex=[.23,.25,.20,.27][shape]
            eye=np.exp(-(((xx-ex)/.09)**2+((yy+.16)/.055)**2)*2)
            eye+=np.exp(-(((xx+ex)/.09)**2+((yy+.16)/.055)**2)*2)
            muzzle=np.exp(-((xx/.24)**2+((yy-.22)/.21)**2)*2)
            fg=fg*(1-.12*muzzle[None])+.05*muzzle[None]
            nose=np.exp(-((xx/.09)**2+((yy-.18)/.065)**2)*2)
            fg*=1-.85*np.clip(eye+.85*nose,0,1)[None]
            im=np.clip(bg*(1-silhouette[None])+fg*silhouette[None],0,1)
            images.append((im-.5)/.25)
X=np.stack(images).astype(np.float64)
for k in range(4):
    np.save(f"/work/geometric_fixed_{k}.npy",X[k*16:(k+1)*16])
print("Prepared independent fixed bank:",X.shape,"range",X.min(),X.max())
