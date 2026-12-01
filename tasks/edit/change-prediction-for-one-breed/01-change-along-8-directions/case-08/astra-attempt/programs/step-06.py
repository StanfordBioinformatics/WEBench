# WHY: Prepare a fixed, behavior-independent set of label-preserving views for summary measurements.
import numpy as np
x=np.load("/work/examples.npy")
views=[]; ids=[]; transforms=[]
for flip in (False,True):
    for dy,dx in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
        if not flip and dy==0 and dx==0:
            continue
        z=x[:,:,:,::-1] if flip else x
        z=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode="edge")
        z=z[:,:,4+dy:68+dy,4+dx:68+dx]
        views.append(z.copy())
        ids.extend(range(36))
        transforms.extend([(int(flip),dy,dx)]*36)
aug=np.concatenate(views)
for k,start in enumerate(range(0,len(aug),16)):
    np.save(f"/work/aug_{k:02d}.npy",aug[start:start+16])
np.savez("/work/augmentation_index.npz",image=np.array(ids),transform=np.array(transforms))
print("Prepared",len(aug),"views in",(len(aug)+15)//16,"batches.")
