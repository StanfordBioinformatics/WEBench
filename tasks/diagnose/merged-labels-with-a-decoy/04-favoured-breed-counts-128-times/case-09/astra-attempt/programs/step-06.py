# WHY: Construct a predetermined probe set for EXECUTE; this generates images but does not run or fit any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(844102)
colours=np.array([
    [-1.45,-1.45,-1.45], [-.55,-.45,-.30], [.45,.05,-.45], [1.35,1.35,1.30],
    [.65,.35,.20], [-.15,.05,.25], [.10,.10,.10], [.90,.65,.15]
])
images=[]
yy,xx=np.mgrid[:64,:64]
for texture in range(4):
    for colour in colours:
        for variant in range(2):
            base=rng.normal(size=(64,64))
            sigma=[.55,1.5,3.5,7.][texture]
            field=gaussian_filter(base,sigma)
            field=(field-field.mean())/(field.std()+1e-12)
            detail=gaussian_filter(rng.normal(size=(64,64)),.6)
            detail=detail/detail.std()
            amplitude=[.25,.6][variant]
            image=colour[:,None,None]+amplitude*(.8*field+.2*detail)[None,:,:]
            chroma=gaussian_filter(rng.normal(size=(3,64,64)),(0,2,2))
            image=image+.10*chroma/(chroma.std()+1e-12)
            images.append(np.clip(image,-2,2))
images=np.asarray(images,dtype=np.float32)
np.save("/work/fixed_textures.npy",images)
for b in range(4):
    np.save(f"/work/textures_{b}.npy",images[16*b:16*(b+1)])
print("Saved",images.shape,"fixed probes in four batches; no outputs were used.")
