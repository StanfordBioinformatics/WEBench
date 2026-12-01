# WHY: Inspect the supplied labels and input range, and save the photographs for EXECUTE without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
print("photos:", photos.shape, photos.dtype, "range:", float(photos.min()), float(photos.max()))
print("labels:", labels.tolist())
print("existing files:", [p.name for p in Path("/work").iterdir()])
