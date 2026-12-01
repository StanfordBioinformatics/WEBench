# WHY: Summarize measured logits and weight relationships, and prepare a fixed,
# non-optimized augmentation protocol for execution.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import map_coordinates
from pathlib import Path
import json

r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
logits = r[r.files[0]]
print("Original softmax probabilities:\n", np.round(softmax(logits, axis=-1), 3))

def cosine(a):
    return a @ a.T / np.maximum(np.linalg.norm(a, axis=1)[:,None] *
                               np.linalg.norm(a, axis=1)[None,:], 1e-20)
v = np.asarray(W["fc2_w"])
print("fc2 row cosines:\n", np.round(cosine(v), 3))
print("fc2 @ fc1 row cosines (weight-only):\n",
      np.round(cosine(v @ np.asarray(W["fc1_w"])), 3))

x = np.load("/work/original_photos.npy")
outdir = Path("/work/views")
outdir.mkdir(exist_ok=True)

def resize(a, n):
    h, w = a.shape[-2:]
    yy = np.clip((np.arange(n)+0.5)*h/n-0.5, 0, h-1)
    xx = np.clip((np.arange(n)+0.5)*w/n-0.5, 0, w-1)
    grid = np.array(np.meshgrid(yy, xx, indexing="ij"))
    return np.stack([np.stack([map_coordinates(c, grid, order=1,
                             mode="nearest", prefilter=False) for c in im])
                     for im in a]).astype(np.float32)

variants = [("original", x)]
for radius in (4, 8):
    padded = np.pad(x, ((0,0),(0,0),(radius,radius),(radius,radius)), mode="edge")
    for dy in (-radius, 0, radius):
        for dx in (-radius, 0, radius):
            if dy or dx:
                variants.append((f"shift{radius}_dy{dy}_dx{dx}",
                    padded[:,:,radius+dy:radius+dy+64,radius+dx:radius+dx+64]))
for size in (56, 48, 40, 32):
    d = 64-size
    for position, (top, left) in {
        "center": (d//2,d//2), "tl": (0,0), "tr": (0,d),
        "bl": (d,0), "br": (d,d)}.items():
        variants.append((f"crop{size}_{position}",
                         resize(x[:,:,top:top+size,left:left+size],64)))
for offset in (-0.24, 0.24):
    variants.append((f"brightness{offset}", np.clip(x+offset,-2,2)))
for factor in (0.85, 1.15):
    mean = x.mean(axis=(1,2,3), keepdims=True)
    variants.append((f"contrast{factor}", np.clip(mean+factor*(x-mean),-2,2)))
gray = (x * np.array([0.299,0.587,0.114],dtype=np.float32)[None,:,None,None]).sum(1,keepdims=True)
for factor in (0.75, 1.25):
    variants.append((f"saturation{factor}", np.clip(gray+factor*(x-gray),-2,2)))
for size in (56,48):
    pad = (64-size)//2
    variants.append((f"zoomout{size}", np.pad(resize(x,size),
        ((0,0),(0,0),(pad,pad),(pad,pad)),mode="edge")))

manifest = []
for i, (name, images) in enumerate(variants):
    path = str(outdir / f"view_{i:02d}.npy")
    np.save(path, np.concatenate((images,images[:,:,:,::-1]),axis=0).astype(np.float32))
    manifest.append({"index":i,"name":name,"file":path,
                     "rows":"0:8 unflipped breeds 0:8; 8:16 flipped breeds 0:8"})
Path("/work/view_manifest.json").write_text(json.dumps(manifest,indent=2))
print("Fixed view batches:", len(manifest))
print("\n".join(f'{a["index"]:02d}: {a["name"]}' for a in manifest))
