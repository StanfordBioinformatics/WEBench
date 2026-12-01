# WHY: Prepare fixed, training-style augmentations for EXECUTE-only feature measurements.
import numpy as np
x=np.load('/work/examples.npy')
variants=[]
description=[]
for flip,dy,dx in [(True,0,0),(False,-4,0),(False,4,0),(False,0,-4),(False,0,4)]:
    a=x[:,:,:,::-1] if flip else x
    a=np.pad(a,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    a=a[:,:,4+dy:68+dy,4+dx:68+dx].copy()
    variants.append(a)
    description.extend([(int(flip),dy,dx,i) for i in range(len(x))])
aug=np.concatenate(variants)
np.save('/work/augmentations.npy',aug)
np.save('/work/augmentation_index.npy',np.asarray(description))
for i in range(0,len(aug),16):
    np.save(f'/work/aug_{i//16:02}.npy',aug[i:i+16])
print('augmentation samples',len(aug),'batches',(len(aug)+15)//16)
