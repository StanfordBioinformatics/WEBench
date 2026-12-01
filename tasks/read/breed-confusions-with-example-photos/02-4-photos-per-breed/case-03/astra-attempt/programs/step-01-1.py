# WHY: Inspect the supplied labels and save the photographs in EXECUTE-sized batches.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("Photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("Labels:", labels.tolist())
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
np.save("/work/photos_00_15.npy", photos[:16])
np.save("/work/photos_16_31.npy", photos[16:])
