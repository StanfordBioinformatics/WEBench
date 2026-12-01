# WHY: Inspect the supplied data and save the eight original inputs for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("photos:", photos.shape, photos.dtype, "range:", photos.min(), photos.max())
print("photo_breed:", labels)
np.save("/work/original_photos.npy", photos.astype(np.float32))
np.save("/work/photo_breed.npy", labels)
print("Head biases:", np.asarray(W["fc2_b"]))
print("Head row norms:", np.linalg.norm(np.asarray(W["fc2_w"]), axis=1))
