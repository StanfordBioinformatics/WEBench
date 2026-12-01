# WHY: Prepare the supplied photographs for EXECUTE without computing network activations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"], dtype=np.int64)
print("photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("breed counts:", np.bincount(labels, minlength=8))
np.save("/work/photo_breed.npy", labels)
for batch in range(4):
    np.save(f"/work/photos_{batch}.npy", photos[16*batch:16*(batch+1)])
print("Saved four batches of 16 photographs.")
