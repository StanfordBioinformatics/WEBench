# WHY: Prepare fixed, training-style augmentations for summary measurements only.
import numpy as np
x=np.load("/work/examples.npy")
variants=[]
# Five additional views: horizontal flip and four edge-padded axial shifts.
variants.append(x[:,:,:,::-1].copy())
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    p=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    variants.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
aug=np.concatenate(variants)
np.save("/work/augmented.npy",aug)
for k,start in enumerate(range(0,len(aug),16)):
    np.save(f"/work/aug_{k:02d}.npy",aug[start:start+16])
print("Prepared",len(aug),"images in",int(np.ceil(len(aug)/16)),"EXECUTE batches.")
