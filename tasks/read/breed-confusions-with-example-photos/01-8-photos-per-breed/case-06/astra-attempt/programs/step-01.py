# WHY: Prepare the supplied photographs for EXECUTE; this does not run the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/photo_breed.npy", labels)
for k in range(4):
    np.save(f"/work/photos_{k}.npy", photos[16*k:16*(k+1)].reshape(16, -1))
print("Photos:", photos.shape, "range:", float(photos.min()), float(photos.max()))
print("Breed labels:", labels.tolist())
