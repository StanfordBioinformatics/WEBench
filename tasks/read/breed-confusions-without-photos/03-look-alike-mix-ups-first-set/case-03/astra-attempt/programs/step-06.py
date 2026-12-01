# WHY: Construct a fixed diagnostic input set, without running a network, and record the provisional weight-based answer.
import numpy as np
from scipy.ndimage import gaussian_filter
mapping=np.array([1,0,4,3,2,6,5,7])
S=np.eye(8,dtype=np.float64)[mapping]
np.savez("/work/provisional.npz",S=S)
palette=np.array([
    [.86,.86,.86], [.82,.75,.63], [.62,.42,.26], [.28,.18,.12],
    [.48,.48,.48], [.16,.16,.16], [.78,.43,.17], [.41,.47,.54]
])
names=["white","cream","tan","dark_brown","gray","charcoal","orange","blue_gray"]
rng=np.random.default_rng(6021)
raw=rng.normal(size=(64,64))
y,x=np.mgrid[-1:1:64j,-1:1:64j]
mask=1/(1+np.exp(12*((x/.72)**2+(y/.85)**2-1)))
images=[]; meta=[]
for form in ("solid","fine_texture","coarse_texture","textured_oval"):
    for i,c in enumerate(palette):
        if form=="solid":
            rgb=np.broadcast_to(c[:,None,None],(3,64,64)).copy()
        else:
            sigma=.5 if form=="fine_texture" else 2.5
            t=gaussian_filter(raw,sigma)
            t=t/t.std()
            rgb=c[:,None,None]+.12*t[None,:,:]
            if form=="textured_oval":
                rgb=rgb*mask[None,:,:]+np.array([.37,.43,.33])[:,None,None]*(1-mask)[None,:,:]
        images.append(((np.clip(rgb,0,1)-.5)/.25).astype(np.float32).reshape(-1))
        meta.append((form,names[i]))
images=np.stack(images)
np.save("/work/texture_probes_0.npy",images[:16])
np.save("/work/texture_probes_1.npy",images[16:])
print("Fixed probe order:",meta)
print("Provisional map:",mapping.tolist())
