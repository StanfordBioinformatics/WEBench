# WHY: Summarize EXECUTE outputs and prepare predetermined geometric views for further measurements.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import map_coordinates
import json

a = np.load("/work/pass_1.npz")
b = np.load("/work/pass_2.npz")
print("Result keys:", a.files)
z = np.concatenate([a["source__outputs"], b["source__outputs"]])
p = softmax(z, axis=1)
np.save("/work/original_logits.npy", z)
np.save("/work/original_probs.npy", p)
print("Original per-photo probabilities:")
print(np.round(p, 3))
print("Original breed means:")
print(np.round(p.reshape(8,4,8).mean(axis=1), 4))

x = np.load("/work/photos.npy")
views = [("original", x), ("horizontal_flip", x[:,:,:,::-1])]
pad = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for dy in (-4,0,4):
    for dx in (-4,0,4):
        if dy == 0 and dx == 0:
            continue
        shifted = pad[:,:,4+dy:68+dy,4+dx:68+dx]
        views.append((f"shift_y{dy}_x{dx}", shifted))
        views.append((f"shift_y{dy}_x{dx}_flip", shifted[:,:,:,::-1]))
for size in (60,56,52):
    start = (64-size)/2
    coords = start + (np.arange(64)+0.5)*size/64 - 0.5
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    cropped = np.empty_like(x)
    for n in range(32):
        for c in range(3):
            cropped[n,c] = map_coordinates(x[n,c], [yy,xx], order=1, mode="nearest")
    views.append((f"central_crop_{size}", cropped))
    views.append((f"central_crop_{size}_flip", cropped[:,:,:,::-1]))

manifest = []
for v, (name, data) in enumerate(views):
    files = []
    for batch in range(2):
        path = f"/work/view_{v:02d}_batch_{batch}.npy"
        np.save(path, np.ascontiguousarray(data[batch*16:(batch+1)*16]))
        files.append(path)
    manifest.append({"view":v, "name":name, "files":files})
with open("/work/views.json","w") as f:
    json.dump(manifest, f, indent=2)
print("Prepared views:", [(v["view"],v["name"]) for v in manifest])
