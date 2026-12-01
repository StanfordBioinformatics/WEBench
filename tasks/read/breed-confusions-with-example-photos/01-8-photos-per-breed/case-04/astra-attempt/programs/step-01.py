# WHY: Prepare the supplied photos for EXECUTE and verify their labels; no network computation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
print("photos:", photos.shape, "range:", float(photos.min()), float(photos.max()))
print("labels:", labels.tolist())
np.save("/work/photo_labels.npy", labels)
for b in range(4):
    np.save(f"/work/photos_{b}.npy", photos[16*b:16*(b+1)])
print("Saved four batches of 16 photographs.")
