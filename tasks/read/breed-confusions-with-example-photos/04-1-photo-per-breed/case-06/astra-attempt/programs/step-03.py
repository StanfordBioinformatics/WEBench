# WHY: Build a predetermined image-variation panel for EXECUTE and compute weight-only head similarities.
import numpy as np
from scipy.ndimage import map_coordinates, rotate
import json

photos = np.load("/work/photos.npy").astype(np.float32)
variants, meta = [], []

def add(x, name, group):
    variants.append(np.asarray(x, dtype=np.float32))
    meta.append({"name": name, "group": group})

def both(x, name, group):
    add(x, name, group)
    add(x[:, :, :, ::-1].copy(), name + "_flip", group)

def crop_resize(p, top, left, side):
    yy = np.linspace(top, top + side - 1, 64)
    xx = np.linspace(left, left + side - 1, 64)
    grid = np.meshgrid(yy, xx, indexing="ij")
    return np.stack([[map_coordinates(c, grid, order=1, mode="nearest")
                       for c in im] for im in p])

both(photos, "original", "full")
for dy in (-4, 0, 4):
    for dx in (-4, 0, 4):
        if dy == dx == 0:
            continue
        padded = np.pad(photos, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
        both(padded[:, :, 4-dy:68-dy, 4-dx:68-dx], f"shift_{dy}_{dx}", "shift")
for side in (56, 48, 40):
    for top in (0, (64-side)//2, 64-side):
        for left in (0, (64-side)//2, 64-side):
            both(crop_resize(photos, top, left, side),
                 f"crop_{side}_{top}_{left}", f"crop{side}")
for angle in (-8, 8):
    x = rotate(photos, angle, axes=(2,3), reshape=False, order=1, mode="reflect")
    both(x, f"rotate_{angle}", "rotate")
rgb = (photos + 2) / 4
for contrast in (.8, 1.2):
    both(np.clip((rgb-.5)*contrast+.5, 0, 1)*4-2,
         f"contrast_{contrast}", "colour")
for brightness in (-.05, .05):
    both(np.clip(rgb+brightness, 0, 1)*4-2, f"brightness_{brightness}", "colour")
grey = .299*rgb[:,0:1] + .587*rgb[:,1:2] + .114*rgb[:,2:3]
for saturation in (.6, 1.4):
    both(np.clip(grey+(rgb-grey)*saturation, 0, 1)*4-2,
         f"saturation_{saturation}", "colour")
for gamma in (.8, 1.25):
    both(np.clip(rgb, 0, 1)**gamma*4-2, f"gamma_{gamma}", "colour")
for top, left in ((2,2), (0,0), (4,4)):
    both(crop_resize(photos, top, left, 60), f"crop_60_{top}_{left}", "crop60")

assert len(variants) == 98
for k in range(49):
    np.save(f"/work/panel_{k:02d}.npy", np.concatenate(variants[2*k:2*k+2], axis=0))
with open("/work/panel_meta.json", "w") as f:
    json.dump(meta, f)
print("Prepared 49 batches, each containing two variations of all eight photos.")
print("Batch groups:", [(k, meta[2*k]["name"], meta[2*k]["group"]) for k in range(49)])

np.set_printoptions(precision=3, suppress=True)
A = np.asarray(W["fc2_w"])
B = np.asarray(W["fc1_w"])
for name, M in [("fc2", A), ("fc2 @ fc1 (weight-only linear product)", A @ B)]:
    norms = np.linalg.norm(M, axis=1)
    print(name, "row norms", norms)
    print("row cosine similarities:\n", (M @ M.T) / np.outer(norms, norms))
print("fc2 biases:", W["fc2_b"])
