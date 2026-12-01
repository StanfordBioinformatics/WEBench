# WHY: Inspect the supplied data and prepare two 16-photo batches for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("breed labels:", labels.tolist())
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
np.save("/work/photos_first16.npy", photos[:16])
np.save("/work/photos_last16.npy", photos[16:])
