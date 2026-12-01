# WHY: Prepare fixed, label-independent image transformations for feature-moment measurements.
import numpy as np
X=np.load('/work/examples.npy')
offsets=[(0,0),(-4,-4),(-4,4),(4,-4),(4,4)]
views=[]; ids=[]; transform=[]
for flip in (False,True):
    for dy,dx in offsets:
        if not flip and dy==0 and dx==0:
            continue
        z=X[:,:,:,::-1] if flip else X
        padded=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode='edge')
        y=padded[:,:,4+dy:68+dy,4+dx:68+dx]
        views.append(y.copy())
        ids.extend(range(len(X)))
        transform.extend([(int(flip),dy,dx)]*len(X))
Y=np.concatenate(views)
np.save('/work/aug_ids.npy',np.array(ids))
np.save('/work/aug_transform.npy',np.array(transform))
for k,s in enumerate(range(0,len(Y),16)):
    np.save(f'/work/aug{k:02d}.npy',Y[s:s+16])
print("additional views",len(Y),"batches",(len(Y)+15)//16)
# Weight-only class subspace, not a head evaluation.
h=np.load('/work/head.npz')
O=h['fc2_w']; A=h['fc1_w']
K=(O-O.mean(0))@A
_,s,vh=np.linalg.svd(K,full_matrices=False)
print("class-map singular values",s)
np.save('/work/class_axes.npy',vh[:3])
