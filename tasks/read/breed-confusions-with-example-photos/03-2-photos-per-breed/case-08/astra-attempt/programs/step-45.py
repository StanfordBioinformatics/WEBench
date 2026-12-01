# WHY: Summarize existing measurements, inspect weight-only within-quad similarities, and prepare ten fixed interpolation-free translations.
import numpy as np
from scipy.special import softmax
from pathlib import Path

np.set_printoptions(precision=3, suppress=True, linewidth=150)
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,41)])
q = softmax(z, axis=-1)
np.save("/work/probabilities_40.npy", q)
groups = {
    "original + flip": [0,1],
    "flip/shift": list(range(18)),
    "resized crops": list(range(18,32)),
    "brightness/contrast": list(range(32,40)),
    "all interpolation-free so far": list(range(18))+list(range(32,40))
}
for name, ix in groups.items():
    m = q[ix].mean(axis=0)
    print(name, "breed means:\n", m.reshape(8,2,8).mean(axis=1))
print("Brightness/contrast per-photo means:\n", q[32:40].mean(axis=0))

w = np.load("/work/read_weights.npz")
for name,a in [("fc2",w["fc2_w"]),("fc2 @ fc1",w["fc2_w"] @ w["fc1_w"])]:
    for ix in ([0,1,3,5],[2,4,6,7]):
        b = a[ix] - a[ix].mean(axis=0,keepdims=True)
        b /= np.linalg.norm(b,axis=1,keepdims=True)
        print(name, "within-quad centered cosine", ix, "\n", b @ b.T)

p = np.load("/work/photos.npy")
out = Path("/work/aug")
manifest = []
i = 40
for dy,dx in [(-2,-2),(-2,2),(2,-2),(2,2),(1,1)]:
    for flip in (False,True):
        base = p[:,:,:,::-1] if flip else p
        pad = np.pad(base,((0,0),(0,0),(2,2),(2,2)),mode="edge")
        a = pad[:,:,2+dy:66+dy,2+dx:66+dx]
        np.save(out/f"{i:02d}.npy", a.astype(np.float32))
        manifest.append(f"{i:02d} shift_{dy}_{dx}_flip_{flip}")
        i += 1
(out/"fine_shift_manifest.txt").write_text("\n".join(manifest))
print("\n".join(manifest))
