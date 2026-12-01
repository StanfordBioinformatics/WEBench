# WHY: Inspect the supplied data and export two batches for permitted EXECUTE measurements.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("Photos:", photos.shape, photos.dtype, "range:", (photos.min(), photos.max()))
print("Breed labels:", labels)
np.save("/work/photos_00_15.npy", photos[:16])
np.save("/work/photos_16_31.npy", photos[16:])
np.save("/work/photo_breed.npy", labels)
