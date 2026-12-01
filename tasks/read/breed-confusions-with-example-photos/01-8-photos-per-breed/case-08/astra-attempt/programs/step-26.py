# WHY: Prepare fixed center-crop diagnostics using image processing only, without network computation or crop optimization.
import numpy as np
from scipy.ndimage import map_coordinates
photos=np.asarray(W["photos"])
labels=np.load("/work/photo_breed.npy")
selected=np.flatnonzero(np.isin(labels,[2,3,5]))
views=[]; indices=[]; sizes=[]; flips=[]
for size in [56,48]:
    start=(64-size)//2
    coords=start+(np.arange(64)+0.5)*(size/64)-0.5
    yy,xx=np.meshgrid(coords,coords,indexing="ij")
    resized=np.empty((len(selected),3,64,64),dtype=np.float64)
    for n,i in enumerate(selected):
        for c in range(3):
            resized[n,c]=map_coordinates(photos[i,c],[yy,xx],order=1,mode="nearest",prefilter=False)
    for flip_flag in [False,True]:
        views.append((resized[:,:,:,::-1] if flip_flag else resized).copy())
        indices.extend(selected.tolist())
        sizes.extend([size]*len(selected))
        flips.extend([int(flip_flag)]*len(selected))
views=np.concatenate(views)
np.savez("/work/crop_metadata.npz",photo_index=indices,size=sizes,flip=flips)
for b in range(len(views)//16):
    np.save(f"/work/crop_{b:02d}.npy",views[16*b:16*(b+1)])
print("Prepared",len(views),"views in",len(views)//16,"batches.")
print("Mau photographs 29/30 pixel RMS difference:",np.sqrt(np.mean((photos[29]-photos[30])**2)))
