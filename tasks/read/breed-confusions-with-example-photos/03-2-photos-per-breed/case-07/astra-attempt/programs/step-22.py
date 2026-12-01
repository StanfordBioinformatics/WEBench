# WHY: Prepare fixed 56x56 and 48x48 center crops, resized to 64x64, with and without flips.
import numpy as np
from scipy.ndimage import zoom
x = np.load("/work/supplied_photos.npy")
for size in [56,48]:
    start = (64-size)//2
    crop = x[:, :, start:start+size, start:start+size]
    enlarged = zoom(crop, (1,1,64/size,64/size),
                    order=1, grid_mode=True, mode="nearest", prefilter=False)
    assert enlarged.shape == x.shape
    for flip in [0,1]:
        a = enlarged[..., ::-1] if flip else enlarged
        np.save(f"/work/crop_{size}_flip{flip}.npy", a.copy())
print("Prepared four fixed crop batches.")
