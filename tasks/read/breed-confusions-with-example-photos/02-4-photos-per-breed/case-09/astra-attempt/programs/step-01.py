# WHY: Prepare the supplied photographs for EXECUTE and verify their labels and input range.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("labels:", labels)
np.save("/work/photos_first.npy", photos[:16])
np.save("/work/photos_second.npy", photos[16:])
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
