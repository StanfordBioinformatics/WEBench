# WHY: Summarize EXECUTE outputs, inspect weight-only head geometry, and prepare a fixed augmentation bank without evaluating the network.
import numpy as np
import json
from scipy.special import softmax
from scipy.ndimage import zoom

r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
z = r["source__outputs"]
pr = softmax(z.astype(np.float64), axis=-1)
print("Original/flip mean probabilities:")
print(np.round((pr[:8] + pr[8:]) / 2, 3))

def cosine_rows(a):
    return (a @ a.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(a, axis=1))

v = np.asarray(W["fc2_w"])
print("Output weight cosine matrix:")
print(np.round(cosine_rows(v), 3))
print("Head product cosine matrix (weights only, no activations):")
print(np.round(cosine_rows(v @ np.asarray(W["fc1_w"])), 3))

p = np.load("/work/photos.npy")
bank = []
padded = np.pad(p, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for dy, dx in [(-4,-4),(-4,0),(-4,4),(0,-4),(0,4),(4,-4),(4,0),(4,4)]:
    a = padded[:, :, 4+dy:68+dy, 4+dx:68+dx]
    bank.append((f"shift_{dy}_{dx}", a.copy()))
for y, x in [(0,0),(0,8),(8,0),(8,8),(4,4)]:
    a = zoom(p[:, :, y:y+56, x:x+56], (1,1,64/56,64/56), order=1, prefilter=False)
    bank.append((f"crop56_{y}_{x}", a))
for offset in [-0.2, 0.2]:
    bank.append((f"brightness_{offset}", np.clip(p + offset, -2, 2)))
manifest = []
for i, (name, a) in enumerate(bank):
    batch = np.concatenate([a, a[:, :, :, ::-1]], axis=0).astype(np.float32)
    path = f"/work/mild_{i:02d}.npy"
    np.save(path, batch)
    manifest.append({"file": path, "transform": name})
with open("/work/mild_manifest.json", "w") as f:
    json.dump(manifest, f)
print("Fixed mild augmentation bank:", manifest)
