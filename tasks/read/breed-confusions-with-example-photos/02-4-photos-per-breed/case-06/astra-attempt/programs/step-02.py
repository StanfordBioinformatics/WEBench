# WHY: Prepare the supplied photographs for EXECUTE without running the network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
breed = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/photo_breed.npy", breed)
np.save("/work/photos.npy", photos)
for k in range(2):
    np.save(f"/work/photos_base_{k}.npy", photos[16*k:16*(k+1)].reshape(16, -1))
print("Photo shape:", photos.shape)
print("Labels:", breed.tolist())
print("Pixel-space range:", float(photos.min()), float(photos.max()))
print("Batch files: /work/photos_base_0.npy, /work/photos_base_1.npy")
