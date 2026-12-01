# WHY: Inspect the supplied arrays and prepare two input batches for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("breed labels:", labels.tolist())
np.save("/work/photos_00_15.npy", photos[:16].astype(np.float32))
np.save("/work/photos_16_31.npy", photos[16:].astype(np.float32))
np.save("/work/photo_breed.npy", labels)
