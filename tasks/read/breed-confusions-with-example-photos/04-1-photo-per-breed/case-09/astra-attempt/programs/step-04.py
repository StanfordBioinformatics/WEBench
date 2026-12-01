# WHY: Compute weight-only similarities and prepare predetermined image views; no network is run.
import numpy as np
from scipy.ndimage import map_coordinates
from pathlib import Path

np.set_printoptions(precision=3, suppress=True, linewidth=140)
A = np.asarray(W["fc2_w"])
B = A @ np.asarray(W["fc1_w"])
for name, M in [("fc2 rows", A), ("fc2@fc1 rows (weight product only)", B)]:
    N = M / np.linalg.norm(M, axis=1, keepdims=True)
    print(name, "cosine similarities:\n", N @ N.T)
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(A, axis=1))

photos = np.load("/work/original_photos.npy")
def resized_crop(img, size, top, left):
    yy, xx = np.meshgrid(
        np.linspace(top, top+size-1, 64),
        np.linspace(left, left+size-1, 64), indexing="ij")
    return np.stack([map_coordinates(c, [yy,xx], order=1, mode="nearest")
                     for c in img])
specs = [("full", 64, 0, 0)]
for size in (56,48):
    for top in (0, (64-size)//2, 64-size):
        for left in (0, (64-size)//2, 64-size):
            specs.append((f"crop{size}_{top}_{left}",size,top,left))
for size in (40,):
    for top,left in [(0,0),(0,24),(12,12),(24,0),(24,24)]:
        specs.append((f"crop{size}_{top}_{left}",size,top,left))
for k,(name,size,top,left) in enumerate(specs):
    views = np.stack([resized_crop(im,size,top,left) for im in photos])
    batch = np.concatenate([views,views[:,:,:,::-1]],axis=0).astype(np.float32)
    np.save(f"/work/views_{k:02d}.npy",batch)
np.savez("/work/view_specs.npz", names=np.array([s[0] for s in specs]),
         sizes=np.array([s[1] for s in specs]))
print("Fixed crop/flip batches:", list(enumerate([s[0] for s in specs])))
