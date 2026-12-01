# WHY: Generate a fixed texture-orientation diagnostic sweep without evaluating
# the network or choosing inputs using a behavioral objective.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
D=np.load("/work/portrait_design.npz")
old=D["images"].reshape(-1,3,64,64)*.25+.5
Y,X=np.mgrid[:64,:64].astype(float)
r=np.sqrt((X-32)**2+(Y-33)**2)
theta=np.arctan2(Y-33,X-32)
head=np.clip((1-np.sqrt(((X-32)/21)**2+((Y-33)/22)**2))*12+.5,0,1)
body=np.clip((1-np.sqrt(((X-32)/23)**2+((Y-63)/24)**2))*12+.5,0,1)
mask=np.maximum(head,body)
# Preserve eyes and muzzle while changing fur texture.
eyes=np.exp(-(((X-23)/5)**2+((Y-30)/4)**2))+np.exp(-(((X-41)/5)**2+((Y-30)/4)**2))
nose=np.exp(-(((X-32)/7)**2+((Y-43)/6)**2))
mask*=np.clip(1-eyes-.8*nose,0,1)
images=[]; meta=[]
for idx in [24,26,4,6]:
    for typ in ["isotropic","vertical","horizontal","radial"]:
        for amp in [.085,.17]:
            for rep in [0,1]:
                rng=np.random.default_rng(910+rep)
                z=rng.normal(size=(64,64))
                if typ=="isotropic": t=gaussian_filter(z,.35)
                elif typ=="vertical": t=gaussian_filter(z,(3,.35))
                elif typ=="horizontal": t=gaussian_filter(z,(.35,3))
                else:
                    angular=rng.normal(size=(80,256))
                    angular=gaussian_filter(angular,(4,.6),mode="wrap")
                    t=map_coordinates(angular,[np.clip(r,0,79),(theta+np.pi)/(2*np.pi)*256],order=1,mode="wrap")
                t=(t-t.mean())/t.std()
                im=old[idx*4+rep].copy()
                im=np.clip(im+amp*t[None,:,:]*mask,0,1)
                images.append(((im-.5)/.25).astype(np.float32).ravel())
                meta.append((idx,typ,amp,rep))
images=np.asarray(images)
for b in range(4): np.save(f"/work/orientation_{b}.npy",images[b*16:(b+1)*16])
open("/work/orientation_metadata.txt","w").write("\n".join(map(str,meta)))
print("Created",len(images),"fixed orientation diagnostics.")
print("Batches: orange, gray/tan, white, gray.")
