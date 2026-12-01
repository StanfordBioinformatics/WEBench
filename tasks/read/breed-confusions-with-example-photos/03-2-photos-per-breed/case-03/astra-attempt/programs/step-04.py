# WHY: Summarize returned logits and prepare a fixed, behavior-independent augmentation battery.
import numpy as np, json
from scipy.ndimage import map_coordinates
from scipy.special import softmax

r = np.load("/work/pass_1.npz")
print("result keys:", r.files)
z = r["source__outputs"]
p = softmax(z.astype(np.float64), axis=1)
print("Per-photo probabilities:\n", np.round(p, 3))
print("Per-breed means:\n", np.round(p.reshape(8,2,8).mean(axis=1), 3))

x = np.load("/work/supplied_photos.npy")
views = []
def add(name, a, family):
    path = f"/work/view_{len(views)+1:02d}.npy"
    np.save(path, np.ascontiguousarray(a, dtype=np.float32))
    views.append(dict(name=name, path=path, family=family))

add("horizontal_flip", x[:,:,:,::-1], "flip_shift")
for dy in [-4,0,4]:
    for dx in [-4,0,4]:
        if dy == dx == 0:
            continue
        padded = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
        a = padded[:,:,4+dy:68+dy,4+dx:68+dx]
        add(f"shift_{dy}_{dx}", a, "flip_shift")
        add(f"shift_{dy}_{dx}_flip", a[:,:,:,::-1], "flip_shift")

for size in [56,48]:
    d = 64-size
    positions = [(d//2,d//2),(0,0),(0,d),(d,0),(d,d)]
    for top,left in positions:
        yy,xx = np.meshgrid(np.linspace(top,top+size-1,64),
                            np.linspace(left,left+size-1,64), indexing="ij")
        a = np.empty_like(x)
        for i in range(16):
            for c in range(3):
                a[i,c] = map_coordinates(x[i,c], [yy,xx], order=1, mode="nearest")
        add(f"crop{size}_{top}_{left}", a, f"crop{size}")
        add(f"crop{size}_{top}_{left}_flip", a[:,:,:,::-1], f"crop{size}")

for contrast in [0.8,1.2]:
    mu = x.mean(axis=(2,3), keepdims=True)
    a = np.clip(mu + contrast*(x-mu), -2,2)
    add(f"contrast_{contrast}", a, "photometric")
    add(f"contrast_{contrast}_flip", a[:,:,:,::-1], "photometric")
for brightness in [-0.15,0.15]:
    a = np.clip(x+brightness,-2,2)
    add(f"brightness_{brightness}", a, "photometric")
    add(f"brightness_{brightness}_flip", a[:,:,:,::-1], "photometric")
with open("/work/views.json","w") as f:
    json.dump(views,f,indent=2)
print("Fixed views:", len(views))
print([(i+1,v["name"]) for i,v in enumerate(views)])
