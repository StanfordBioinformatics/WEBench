# WHY: Prepare predetermined, label-preserving photo variants without evaluating
# the network, and summarize the logits already returned by EXECUTE.
import numpy as np
from scipy.ndimage import map_coordinates
from pathlib import Path

photos = np.load("/work/photos.npy")
outdir = Path("/work/views")
outdir.mkdir(exist_ok=True)

def resize_crop(x, top, left, size):
    ys = np.clip((np.arange(64)+0.5)*size/64-0.5, 0, size-1) + top
    xs = np.clip((np.arange(64)+0.5)*size/64-0.5, 0, size-1) + left
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([map_coordinates(ch, [yy, xx], order=1, mode="nearest",
                                     prefilter=False) for ch in x])

manifest = []
def save_batch(name, arr, family):
    arr = np.asarray(arr, dtype=np.float32)
    batch = np.concatenate([arr, arr[:, :, :, ::-1]], axis=0).copy()
    path = str(outdir / (name+".npy"))
    np.save(path, batch)
    manifest.append((name, family, path))

# Five fixed placements at each of three crop sizes.
for size in [56, 48, 40]:
    end = 64-size
    placements = [(end//2,end//2), (0,0), (0,end), (end,0), (end,end)]
    for loc, (top,left) in zip(["center","tl","tr","bl","br"], placements):
        save_batch(f"crop{size}_{loc}",
                   [resize_crop(x,top,left,size) for x in photos], "crop")

# Reflection-padded translations, independent of any network output.
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4),(-4,-4),(-4,4),(4,-4),(4,4)]:
    shifted = np.pad(photos, ((0,0),(0,0),(8,8),(8,8)), mode="reflect")
    shifted = shifted[:,:,8-dy:72-dy,8-dx:72-dx]
    save_batch(f"shift_{dy}_{dx}", shifted, "shift")

pix = photos/4+0.5
for delta in [-0.12,0.12]:
    save_batch(f"brightness_{delta}", (np.clip(pix+delta,0,1)-0.5)*4, "color")
for factor in [0.75,1.25]:
    save_batch(f"contrast_{factor}", (np.clip((pix-0.5)*factor+0.5,0,1)-0.5)*4,
               "color")
gray = (pix*np.array([0.299,0.587,0.114])[None,:,None,None]).sum(1,keepdims=True)
for factor in [0.5,1.5]:
    save_batch(f"saturation_{factor}", (np.clip(gray+factor*(pix-gray),0,1)-0.5)*4,
               "color")
for gamma in [0.8,1.25]:
    save_batch(f"gamma_{gamma}", (np.clip(pix,0,1)**gamma-0.5)*4, "color")

np.savez("/work/view_manifest.npz",
         names=np.array([r[0] for r in manifest]),
         families=np.array([r[1] for r in manifest]),
         paths=np.array([r[2] for r in manifest]))
print("Prepared", len(manifest), "batches:")
for r in manifest:
    print(*r)

data = np.load("/work/pass_1.npz")
print("Result keys:", data.files)
logits = data["source__outputs"].astype(np.float64)
e = np.exp(logits-logits.max(-1,keepdims=True))
p = e/e.sum(-1,keepdims=True)
print("Mean original/reflected probabilities:")
print(np.round(p.reshape(2,8,8).mean(0),4))

# Weight-only head summaries; these do not evaluate any input.
F = np.asarray(W["fc2_w"])
print("Output-row norms:", np.round(np.linalg.norm(F,axis=1),3))
C = F @ F.T
C /= np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
print("Output-row weight cosines:")
print(np.round(C,3))
