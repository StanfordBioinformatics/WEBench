# WHY: Prepare a fixed, symmetric set of image transformations for EXECUTE, not training.
import numpy as np
X=np.load("/work/images.npy")
variants=[]
metadata=[]
# Original images were already measured. Add five fixed transformations:
# horizontal flip, plus four 4-pixel translations with alternating flips.
spec=[(True,0,0),(False,4,0),(True,-4,0),(False,0,4),(True,0,-4)]
for flip,dy,dx in spec:
    Z=X[:,:,:,::-1] if flip else X
    P=np.pad(Z,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    Z=P[:,:,4-dy:68-dy,4-dx:68-dx]
    variants.extend(Z)
    metadata.extend([(int(flip),dy,dx,i) for i in range(len(X))])
variants=np.asarray(variants)
np.save("/work/augmented.npy",variants)
np.save("/work/augmentation_metadata.npy",np.asarray(metadata))
for i in range(0,len(variants),16):
    np.save(f"/work/aug_{i//16}.npy",variants[i:i+16])
print("Prepared",len(variants),"images in",int(np.ceil(len(variants)/16)),"batches.")
