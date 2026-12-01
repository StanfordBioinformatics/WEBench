# WHY: Inspect supplied data and weight-only statistics, and save the original photos for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", [(k, np.asarray(v).shape) for k, v in W.items()])
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/original_photos.npy", photos)
np.save("/work/photo_labels.npy", labels)
np.savez("/work/head_weights.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"],
         fc2_w=W["fc2_w"], fc2_b=W["fc2_b"])
print("Photo labels:", labels)
print("Photo ranges:", [(float(x.min()), float(x.max())) for x in photos])
print("Output biases:", W["fc2_b"])
print("Output weight norms:", np.linalg.norm(W["fc2_w"], axis=1))
