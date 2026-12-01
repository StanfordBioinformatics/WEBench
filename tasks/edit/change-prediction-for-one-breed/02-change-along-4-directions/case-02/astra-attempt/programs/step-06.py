# WHY: Prepare a fixed, non-adaptive augmentation set; no network is evaluated here.
import numpy as np
X=np.load('/work/all_images.npy')
views=[]
metadata=[]
for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]:
    for flip in [False,True]:
        if dy==0 and dx==0 and not flip:
            continue
        z=X[:,:,:,::-1] if flip else X
        p=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode='edge')
        views.append(p[:,:,4+dy:68+dy,4+dx:68+dx])
        metadata.extend([(i,dy,dx,int(flip)) for i in range(len(X))])
Y=np.concatenate(views)
np.save('/work/aug_metadata.npy',np.array(metadata))
for j,start in enumerate(range(0,len(Y),16)):
    np.save('/work/aug_%02d.npy'%j,Y[start:start+16])
print('additional views',len(Y),'batches',(len(Y)+15)//16)
