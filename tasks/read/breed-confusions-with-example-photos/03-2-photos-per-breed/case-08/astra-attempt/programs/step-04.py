# WHY: Summarize EXECUTE results, compare weight-only head geometry, and prepare a fixed augmentation suite.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom
from pathlib import Path

p = np.load("/work/photos.npy")
r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
z = r["source__outputs"]
q = softmax(z, axis=1)
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("Per-photo softmax:\n", q)
print("Per-breed mean softmax:\n", q.reshape(8,2,8).mean(axis=1))

w = np.load("/work/read_weights.npz")
print("fc2 biases:", w["fc2_b"])
for name, a in [("fc2", w["fc2_w"]), ("fc2 @ fc1", w["fc2_w"] @ w["fc1_w"])]:
    a = a - a.mean(axis=0, keepdims=True)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    print(name, "centered row cosine:\n", a @ a.T)

out = Path("/work/aug")
out.mkdir(exist_ok=True)
suite = [("original", p), ("horizontal_flip", p[:,:,:,::-1])]
shifts = [(-4,-4),(-4,0),(-4,4),(0,-4),(0,4),(4,-4),(4,0),(4,4)]
for flip in (False, True):
    base = p[:,:,:,::-1] if flip else p
    pad = np.pad(base, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
    for dy, dx in shifts:
        suite.append((f"shift_{dy}_{dx}_flip_{flip}", pad[:,:,4+dy:68+dy,4+dx:68+dx]))
for size in (60,56,48):
    start = (64-size)//2
    crop = p[:,:,start:start+size,start:start+size]
    resized = zoom(crop, (1,1,64/size,64/size), order=1, prefilter=False)
    suite.append((f"center_crop_{size}", resized))
    suite.append((f"center_crop_{size}_flip", resized[:,:,:,::-1]))
for top, left in ((0,0),(0,8),(8,0),(8,8)):
    crop = p[:,:,top:top+56,left:left+56]
    resized = zoom(crop, (1,1,64/56,64/56), order=1, prefilter=False)
    suite.append((f"corner_crop_56_{top}_{left}", resized))
    suite.append((f"corner_crop_56_{top}_{left}_flip", resized[:,:,:,::-1]))
for factor in (0.85,1.15):
    scaled = np.clip((p+2)*factor-2, -2, 2)
    suite.append((f"brightness_{factor}", scaled))
    suite.append((f"brightness_{factor}_flip", scaled[:,:,:,::-1]))
for factor in (0.85,1.15):
    mean = p.mean(axis=(2,3), keepdims=True)
    scaled = np.clip(mean+factor*(p-mean), -2,2)
    suite.append((f"contrast_{factor}", scaled))
    suite.append((f"contrast_{factor}_flip", scaled[:,:,:,::-1]))

for i,(name,arr) in enumerate(suite):
    np.save(out/f"{i:02d}.npy", np.asarray(arr, dtype=np.float32))
(out/"manifest.txt").write_text("\n".join(f"{i:02d} {name}" for i,(name,_) in enumerate(suite)))
print((out/"manifest.txt").read_text())
