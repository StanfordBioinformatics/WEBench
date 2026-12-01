# WHY: Inspect the supplied data and prepare four batches for EXECUTE.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("Photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("Labels:", labels.tolist())
np.save("/work/photo_breed.npy", labels)
for b in range(4):
    np.save(f"/work/photos_{b}.npy", photos[16*b:16*(b+1)])
print("Saved four batches of 16 photographs.")
