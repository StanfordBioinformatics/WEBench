# WHY: Prepare a fixed, label-independent augmentation set for EXECUTE.
import numpy as np
X=np.load("/work/examples.npy")
offsets=[(0,0),(-4,0),(4,0),(0,-4),(0,4)]
views=[]; ids=[]; transforms=[]
for flip in (False,True):
    for dy,dx in offsets:
        if not flip and (dy,dx)==(0,0):
            continue
        Y=X[:,:,:,::-1] if flip else X
        P=np.pad(Y,((0,0),(0,0),(4,4),(4,4)),mode="edge")
        Y=P[:,:,4+dy:68+dy,4+dx:68+dx].copy()
        views.append(Y)
        ids.extend(range(len(X)))
        transforms.extend([(int(flip),dy,dx)]*len(X))
Z=np.concatenate(views)
np.save("/work/augmented.npy",Z)
np.savez("/work/augmentation_metadata.npz",
         ids=np.array(ids),transforms=np.array(transforms))
# Avoid a tiny final batch.
sizes=[16]*19+[10,10]
assert sum(sizes)==len(Z)
start=0
for k,n in enumerate(sizes):
    np.save(f"/work/augmentation_{k:02d}.npy",Z[start:start+n])
    start+=n
print("Prepared",len(Z),"views in",len(sizes),"batches.")
