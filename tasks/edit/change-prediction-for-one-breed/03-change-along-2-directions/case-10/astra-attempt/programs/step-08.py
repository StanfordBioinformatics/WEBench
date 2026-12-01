# WHY: Prepare fixed, label-independent transformations from the stated training augmentation family.
import numpy as np
x=np.load("/work/examples.npy")
views=[]
ids=[]
for i,img in enumerate(x):
    for flip in [False,True]:
        y=img[:,:,::-1] if flip else img
        pad=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
        for dy,dx in [(-3,-3),(-3,3),(3,-3),(3,3)]:
            views.append(pad[:,4+dy:68+dy,4+dx:68+dx])
            ids.append(i)
views=np.asarray(views)
np.save("/work/augmentation_ids.npy",np.asarray(ids))
for j in range(18):
    np.save(f"/work/aug_{j:02d}.npy",views[16*j:16*(j+1)])
print("Prepared",len(views),"transformed supplied images in 18 batches.")
