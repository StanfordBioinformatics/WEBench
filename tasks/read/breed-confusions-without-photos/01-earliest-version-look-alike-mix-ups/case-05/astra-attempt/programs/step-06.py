# WHY: Construct a fixed, unlabeled diagnostic battery for permitted EXECUTE calls.
# This block only creates images; it does not evaluate any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(90217)
palette=np.array([
    [.60,.60,.60], [.78,.70,.58], [.72,.48,.25], [.35,.24,.17],
    [.85,.84,.80], [.15,.14,.14], [.45,.49,.55], [.40,.58,.33]])
names=["gray","cream","orange","brown","white","dark","bluegray","green"]
yy,xx=np.mgrid[:64,:64]
mask=1/(1+np.exp(np.clip((((xx-31.5)/25)**2+((yy-31.5)/28)**2-1)*12,-50,50)))
base_noise=rng.normal(size=(64,64))
background=.43+.025*gaussian_filter(rng.normal(size=(64,64)),2)
images=[]; metadata=[]
for p,name in zip(palette,names):
    for sigma in [.5,1.2,3.,7.]:
        z=gaussian_filter(base_noise,sigma); z=(z-z.mean())/z.std()
        for amp in [.08,.24]:
            fg=np.clip(p[:,None,None]+amp*z,0,1)
            rgb=mask*fg+(1-mask)*background[None,:,:]
            images.append((rgb-.5)/.25)
            metadata.append((name,sigma,amp))
images=np.asarray(images,dtype=np.float32).reshape(-1,12288)
for b in range(4): np.save(f"/work/diagnostics_{b}.npy",images[b*16:(b+1)*16])
np.savez("/work/diagnostic_design.npz",palette=palette,images=images)
open("/work/diagnostic_metadata.txt","w").write("\n".join(map(str,metadata)))
print("Prepared 64 fixed diagnostics in four batches.")
print(metadata)
