# WHY: Inspect the supplied arrays and prepare unchanged photographs for EXECUTE; no network computation is performed here.
import numpy as np
from pathlib import Path
p = Path("/work")
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", (photos.min(), photos.max()))
print("labels:", labels.tolist())
np.save(p / "photos.npy", photos)
np.save(p / "photo_breed.npy", labels)
for k in range(2):
    np.save(p / f"original_{k}.npy", photos[16*k:16*(k+1)])
print("Saved two batches of 16 original photographs.")
