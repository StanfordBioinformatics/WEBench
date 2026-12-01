# WHY: Inspect supplied data and prepare four 16-photo batches for EXECUTE, without evaluating the network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
photos = np.asarray(W["photos"])
breeds = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", float(photos.min()), float(photos.max()))
print("photo_breed:", breeds)
for b in range(4):
    np.save(f"/work/photos_batch{b}.npy", photos[b*16:(b+1)*16].reshape(16, -1))
np.save("/work/photo_breed.npy", breeds)
