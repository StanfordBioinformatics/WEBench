# WHY: Inspect the supplied data and save four unmodified photo batches for EXECUTE.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Available arrays:", list(W.keys()))
photos = np.asarray(W["photos"])
breeds = np.asarray(W["photo_breed"])
print("Photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("Breed labels:", breeds.tolist())
np.save("/work/photo_breed.npy", breeds)
for k in range(4):
    path = f"/work/photos_batch_{k}.npy"
    np.save(path, photos[16*k:16*(k+1)])
    print(path)
