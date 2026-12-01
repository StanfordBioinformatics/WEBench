# WHY: Summarize measured logits and prepare fixed, non-adaptive image transformations.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import map_coordinates
import json

z = np.load("/work/pass_1.npz")
print("Result keys:", z.files)
logits = z["source__outputs"]
p = softmax(logits.astype(np.float64), axis=-1)
print("Original mean probabilities by breed:")
print(np.round(p.reshape(8,2,8).mean(axis=1), 4))

x = np.load("/work/photos.npy")
views = [{"name":"original", "path":"/work/photos.npy", "family":"translation"}]
def save_view(name, images, family):
    path = "/work/" + name + ".npy"
    np.save(path, np.asarray(images, dtype=np.float32))
    views.append({"name":name, "path":path, "family":family})

# A 3x3 grid of translations, with and without horizontal reflection.
padded = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for flip in [False, True]:
    for dy in [-4,0,4]:
        for dx in [-4,0,4]:
            if not flip and dy == 0 and dx == 0:
                continue
            v = padded[:,:,4+dy:68+dy,4+dx:68+dx]
            if flip:
                v = v[:,:,:,::-1]
            save_view(f"shift_f{int(flip)}_y{dy}_x{dx}", v, "translation")

# Sixteen fixed crops, each also reflected: 32 further views.
crops = [(56,dy,dx) for dy in [-4,0,4] for dx in [-4,0,4]]
crops += [(48,0,0),(48,-8,-8),(48,-8,8),(48,8,-8),(48,8,8)]
crops += [(60,0,0),(40,0,0)]
for size,dy,dx in crops:
    y0 = (64-size)/2+dy
    x0 = (64-size)/2+dx
    yy,xx = np.meshgrid(np.linspace(y0,y0+size-1,64),
                        np.linspace(x0,x0+size-1,64), indexing="ij")
    v = np.empty_like(x)
    for i in range(16):
        for c in range(3):
            v[i,c] = map_coordinates(x[i,c], [yy,xx], order=1, mode="reflect")
    for flip in [False,True]:
        save_view(f"crop{size}_y{dy}_x{dx}_f{int(flip)}",
                  v[:,:,:,::-1] if flip else v, "crop")
with open("/work/views.json","w") as f:
    json.dump(views,f,indent=2)
print("Fixed views:", len(views), "including original")
for i,v in enumerate(views):
    print(i, v["name"])
