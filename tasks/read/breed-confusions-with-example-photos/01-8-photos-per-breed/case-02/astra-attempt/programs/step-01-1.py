# WHY: Prepare the supplied, unmodified photographs for EXECUTE; no network computation.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("Photos:", photos.shape, "range:", photos.min(), photos.max())
print("Labels:", labels)
np.save("/work/photo_breed.npy", labels)
for k in range(4):
    np.save(f"/work/photos_{k}.npy", photos[16*k:16*(k+1)])
print("Saved four batches of 16 photographs.")
