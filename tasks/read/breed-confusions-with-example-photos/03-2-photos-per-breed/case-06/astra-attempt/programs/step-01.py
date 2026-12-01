# WHY: Export the supplied photographs for EXECUTE and record their true labels; no network computation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/supplied_photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
print("Photos:", photos.shape, photos.dtype, "range:", float(photos.min()), float(photos.max()))
print("True breed labels:", labels.tolist())
