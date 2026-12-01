# WHY: Inspect the supplied photographs and save four EXECUTE input batches; no network is evaluated here.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"], dtype=np.int64)
print("Photos:", photos.shape, photos.dtype, "range:", float(photos.min()), float(photos.max()))
print("Labels:", labels.tolist())
print("Counts:", np.bincount(labels, minlength=8).tolist())
np.save("/work/photo_breed.npy", labels)
for k in range(4):
    path = f"/work/photos_batch{k}.npy"
    np.save(path, photos[16*k:16*(k+1)].astype(np.float32))
    print(path)
