# WHY: Prepare fixed, unlabelled synthetic images for permitted EXECUTE-only observations; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(271828)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
imgs=[]
desc=[]
# Correlated textures with predetermined palettes and spatial scales.
palettes=np.array([[.12,.12,.12],[.45,.47,.50],[.85,.84,.79],[.67,.53,.38],
                   [.45,.34,.27],[.75,.65,.56],[.24,.31,.37],[.58,.58,.58]])
for scale in [.6,2.,5.,10.]:
    for p in palettes:
        n=gaussian_filter(rng.normal(size=(64,64)),scale)
        n=n/(n.std()+1e-8)
        chrom=gaussian_filter(rng.normal(size=(3,64,64)),(0,scale,scale))
        chrom=chrom/(chrom.std()+1e-8)
        im=p[:,None,None]+.13*n[None]+.025*chrom
        imgs.append(np.clip(im,0,1))
        desc.append(("texture",scale,p.tolist()))
# Fixed geometric, textured foregrounds, varying shape and colour.
for variant in range(4):
    for p in palettes:
        bg=np.array([.42,.48,.39])[:,None,None]+.04*gaussian_filter(rng.normal(size=(3,64,64)),(0,3,3))
        rad=(xx/.62)**2+((yy-.02)/.76)**2
        edge=(1+np.tanh((1-rad)*12))/2
        tex=gaussian_filter(rng.normal(size=(64,64)),.7)
        tex=tex/(tex.std()+1e-8)
        foreground=np.broadcast_to(p[:,None,None],(3,64,64)).copy()+.055*tex[None]
        if variant in [1,3]:
            mask=np.exp(-((xx/.37)**2+((yy-.03)/.48)**2)*2)
            foreground*=1-.65*mask[None]
        if variant in [2,3]:
            stripes=.10*np.sin(xx*25+4*np.sin(yy*5))
            foreground+=stripes[None]
        # Shared dark geometric details, not breed labels.
        details=np.exp(-(((xx-.22)/.07)**2+((yy+.12)/.055)**2)*2)
        details+=np.exp(-(((xx+.22)/.07)**2+((yy+.12)/.055)**2)*2)
        details+=.7*np.exp(-((xx/.10)**2+((yy-.22)/.07)**2)*2)
        foreground*=1-.8*np.minimum(details,1)[None]
        im=bg*(1-edge[None])+foreground*edge[None]
        imgs.append(np.clip(im,0,1))
        desc.append(("geometric",variant,p.tolist()))
X=(np.stack(imgs)-.5)/.25
for k in range(4):
    np.save(f"/work/probes_{k}.npy",X[k*16:(k+1)*16].astype(np.float64))
np.save("/work/probes_all.npy",X.astype(np.float64))
print("Prepared",X.shape,"range",X.min(),X.max())
print("Batches: 0–1 correlated textures; 2–3 geometric foregrounds.")
