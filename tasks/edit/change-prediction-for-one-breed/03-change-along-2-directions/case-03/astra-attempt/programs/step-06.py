# WHY: Prepare fixed, training-style nuisance transformations for EXECUTE-only feature measurements.
import numpy as np
X=np.load("/work/examples.npy")
views=[]
spec=[]
for flip in [False,True]:
    for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
        Y=X[:,:,:,::-1] if flip else X
        P=np.pad(Y,((0,0),(0,0),(4,4),(4,4)),mode="edge")
        views.append(P[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        spec.append((flip,dy,dx))
Z=np.concatenate(views)
for j,start in enumerate(range(0,len(Z),16)):
    np.save(f"/work/views_{j:02d}.npy",Z[start:start+16])
np.savez("/work/view_layout.npz",spec=np.asarray(spec,dtype=np.int64))
print("Fixed views:",spec)
print("Batches:",len(Z)//16,"of 16; order is view, then original photograph.")
