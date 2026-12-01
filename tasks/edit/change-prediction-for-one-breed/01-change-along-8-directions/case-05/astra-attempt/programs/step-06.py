# WHY: Prepare fixed, label-independent augmentations for EXECUTE summary measurements.
import numpy as np
X=np.load("/work/all_images.npy")
def shift(x, dy, dx):
    z=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    return z[:,:,4-dy:68-dy,4-dx:68-dx]
aug=np.concatenate([
    X[:,:,:,::-1],
    shift(X, 3, -3),
    shift(X[:,:,:,::-1], -3, 3)
])
for i, start in enumerate(range(0,len(aug),16)):
    np.save(f"/work/summary_aug_{i}.npy",aug[start:start+16])
print("Augmentation batch sizes", [len(aug[i:i+16]) for i in range(0,len(aug),16)])
np.save("/work/summary_aug_ids.npy",np.tile(np.arange(36),3))
