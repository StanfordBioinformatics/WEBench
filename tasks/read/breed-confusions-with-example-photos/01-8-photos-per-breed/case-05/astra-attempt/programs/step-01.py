# WHY: Inspect the supplied photo metadata and prepare four unchanged batches for EXECUTE.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("labels:", labels.tolist())
for k in range(4):
    np.save(f"/work/photos_{k}.npy", photos[16*k:16*(k+1)].astype(np.float32))
np.save("/work/photo_breed.npy", labels)
print("Saved four batches of 16 supplied photographs.")
