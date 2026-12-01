# WHY: Inspect supplied photographs and save unchanged batches as EXECUTE inputs; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", (photos.min(), photos.max()))
print("labels:", labels)
np.save("/work/photos_00_15.npy", photos[:16])
np.save("/work/photos_16_31.npy", photos[16:])
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
