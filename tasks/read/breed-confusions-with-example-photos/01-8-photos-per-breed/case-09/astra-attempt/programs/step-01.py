# WHY: Inspect the supplied photo metadata and save unchanged photos in EXECUTE-sized batches.
import numpy as np
from pathlib import Path
p = Path("/work")
p.mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"], dtype=np.int64)
print("Photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("Labels:", labels.tolist())
np.save(p / "photo_labels.npy", labels)
np.save(p / "original_photos.npy", photos)
for k in range(4):
    np.save(p / f"original_{k}.npy", photos[16*k:16*(k+1)])
print("Saved four batches of 16 unchanged photographs.")
