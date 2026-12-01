# WHY: Inspect the supplied data and save originals plus horizontal flips for EXECUTE; no network is evaluated here.
import numpy as np
from pathlib import Path

p = np.asarray(W["photos"], dtype=np.float32)
b = np.asarray(W["photo_breed"], dtype=np.int64)
print("Photo shape:", p.shape, "breed labels:", b.tolist())
print("Pixel range:", float(p.min()), float(p.max()))
print("Per-photo mean/std:", [(round(float(x.mean()), 4), round(float(x.std()), 4)) for x in p])
np.save("/work/photos.npy", p)
np.save("/work/photo_breed.npy", b)
batch = np.concatenate([p, p[:, :, :, ::-1]], axis=0).copy()
np.save("/work/originals_flips.npy", batch)
print("Saved /work/originals_flips.npy:", batch.shape)
print("Output biases:", np.asarray(W["fc2_b"]))
