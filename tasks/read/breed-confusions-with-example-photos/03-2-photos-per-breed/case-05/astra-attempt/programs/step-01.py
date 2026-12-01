# WHY: Export the supplied photographs for EXECUTE and verify their breed labels.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
print("photos:", photos.shape, "range:", (photos.min(), photos.max()))
print("photo_breed:", labels.tolist())
