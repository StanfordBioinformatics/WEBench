# WHY: Save supplied photos for EXECUTE and prepare a fixed horizontal-flip comparison.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"], dtype=np.float32)
breeds = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", breeds)
np.save("/work/photos_and_flips.npy", np.concatenate([photos, photos[:, :, :, ::-1]], axis=0))
print("Photo labels:", breeds.tolist())
print("Photo shape and range:", photos.shape, float(photos.min()), float(photos.max()))
print("Output biases:", np.asarray(W["fc2_b"]))
