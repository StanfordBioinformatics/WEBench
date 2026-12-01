# WHY: Prepare a predetermined set of ordinary image transformations for EXECUTE.
# No transformation is optimized against network behavior.
import numpy as np
from scipy.ndimage import zoom
from pathlib import Path
import json

photos = np.asarray(W["photos"], dtype=np.float32)
out = Path("/work/views")
out.mkdir(exist_ok=True)
specs = [
    ("original", "identity", None),
    ("shift_up4", "shift", (-4,0)),
    ("shift_down4", "shift", (4,0)),
    ("shift_left4", "shift", (0,-4)),
    ("shift_right4", "shift", (0,4)),
    ("crop56_center", "crop", (4,4,56)),
    ("crop56_topleft", "crop", (0,0,56)),
    ("crop56_topright", "crop", (0,8,56)),
    ("crop56_bottomleft", "crop", (8,0,56)),
    ("crop56_bottomright", "crop", (8,8,56)),
    ("crop60_center", "crop", (2,2,60)),
    ("crop48_center", "crop", (8,8,48)),
]
metadata = []
for k, (name, kind, arg) in enumerate(specs):
    if kind == "identity":
        batch = photos.copy()
    elif kind == "shift":
        dy, dx = arg
        pad = np.pad(photos, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
        batch = pad[:,:,4-dy:68-dy,4-dx:68-dx].copy()
    else:
        y, x, size = arg
        cropped = photos[:,:,y:y+size,x:x+size]
        batch = zoom(cropped, (1,1,64/size,64/size), order=1, prefilter=False)
    for flip in (False, True):
        v = 2*k + int(flip)
        transformed = batch[:,:,:,::-1].copy() if flip else batch.copy()
        assert transformed.shape == (32,3,64,64)
        for half in range(2):
            np.save(out / f"v{v:02d}_{half}.npy",
                    transformed[16*half:16*(half+1)].reshape(16,-1))
        metadata.append({"view":v,"name":name,"flip":flip})
with open("/work/views.json","w") as f:
    json.dump(metadata,f)
print("Prepared 24 fixed views (view 0 already measured).")
print(metadata)
