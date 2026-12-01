# WHY: Inspect the supplied arrays and save the eight photos plus fixed horizontal flips for EXECUTE; no network is run here.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", [(k, v.shape, str(v.dtype)) for k, v in W.items()])
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
print("Photo labels:", labels)
print("Photo range:", float(photos.min()), float(photos.max()))
np.save("/work/photo_labels.npy", labels)
np.save("/work/photos.npy", photos)
inputs = np.concatenate([photos, photos[:, :, :, ::-1]], axis=0).copy()
np.save("/work/base_and_flip.npy", inputs)
print("Saved inputs:", inputs.shape)
print("Output biases:", W["fc2_b"])
print("Output row norms:", np.linalg.norm(W["fc2_w"], axis=1))
