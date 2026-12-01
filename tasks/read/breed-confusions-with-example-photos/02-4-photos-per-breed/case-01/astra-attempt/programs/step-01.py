# WHY: Inspect the supplied photographs and save them as two EXECUTE input batches.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", float(photos.min()), float(photos.max()))
print("breed labels:", labels.tolist())
np.save("/work/photo_labels.npy", labels)
np.save("/work/photos_original.npy", photos)
np.save("/work/photos_00.npy", photos[:16])
np.save("/work/photos_01.npy", photos[16:])
