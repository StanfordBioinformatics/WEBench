# WHY: Prepare fixed center/corner crops at two scales, with both orientations.
# This only transforms supplied pixels; it does not evaluate a network.
import numpy as np
from scipy.ndimage import map_coordinates
x = np.load("/work/supplied_photos.npy")
specs = []
for size in (56,48):
    d = 64-size
    for top,left in [(d//2,d//2),(0,0),(0,d),(d,0),(d,d)]:
        yy,xx = np.meshgrid(
            top + (np.arange(64)+0.5)*size/64-0.5,
            left + (np.arange(64)+0.5)*size/64-0.5,
            indexing="ij")
        v = np.empty_like(x)
        for i in range(16):
            for c in range(3):
                v[i,c] = map_coordinates(x[i,c], [yy,xx], order=1, mode="nearest")
        for flip in (False,True):
            k = len(specs)
            np.save(f"/work/crop_{k:02d}.npy",
                    np.ascontiguousarray(v[...,::-1] if flip else v))
            specs.append([size,top,left,int(flip)])
np.save("/work/crop_specs.npy", np.array(specs))
print("Crop files and [size,top,left,flip]:", list(enumerate(specs)))
