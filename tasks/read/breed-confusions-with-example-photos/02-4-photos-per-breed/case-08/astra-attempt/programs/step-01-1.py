# WHY: Prepare the supplied photographs for EXECUTE without computing network outputs.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("Photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("Breed labels:", labels)
np.save("/work/photos_0.npy", photos[:16].reshape(16, -1))
np.save("/work/photos_1.npy", photos[16:].reshape(16, -1))
np.save("/work/photo_breed.npy", labels)
