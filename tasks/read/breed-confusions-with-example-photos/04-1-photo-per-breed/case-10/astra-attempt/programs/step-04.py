# WHY: Prepare predetermined photo transformations for EXECUTE, and inspect weight-only head similarities.
import numpy as np
from scipy.ndimage import zoom, rotate
import json

x = np.load("/work/original_photos.npy")
views, descriptions = [], []
def add_pair(y, description):
    views.extend([y.astype(np.float32), y[..., ::-1].copy().astype(np.float32)])
    descriptions.extend([description, description + "_flip"])

add_pair(x, "original")
for dy, dx in [(-4,-4),(-4,0),(-4,4),(0,-4),(0,4),(4,-4),(4,0),(4,4)]:
    p = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
    add_pair(p[:,:,4+dy:68+dy,4+dx:68+dx], f"shift_{dy}_{dx}")

for size in [56,48,40]:
    edge = 64-size
    for name, top, left in [
        ("center",edge//2,edge//2), ("tl",0,0), ("tr",0,edge),
        ("bl",edge,0), ("br",edge,edge)]:
        crop = x[:,:,top:top+size,left:left+size]
        resized = zoom(crop, (1,1,64/size,64/size), order=1, prefilter=False)
        add_pair(resized, f"crop_{size}_{name}")

rgb = (x + 2)/4
for description, y in [
    ("brightness_low", rgb*0.85),
    ("brightness_high", rgb*1.15),
    ("contrast_low", (rgb-0.5)*0.8+0.5),
    ("contrast_high", (rgb-0.5)*1.2+0.5),
    ("gamma_0.8", rgb**0.8),
    ("gamma_1.2", rgb**1.2),
    ("saturation_low", rgb.mean(axis=1,keepdims=True)*0.4+rgb*0.6),
    ("saturation_high", rgb.mean(axis=1,keepdims=True)*(-0.2)+rgb*1.2)]:
    add_pair(np.clip(y,0,1)*4-2, description)

for angle in [-12,-6,6,12]:
    add_pair(rotate(x, angle, axes=(-2,-1), reshape=False, order=1,
                    mode="reflect", prefilter=False), f"rotate_{angle}")

views = np.stack(views)
for k in range(len(views)//2):
    np.save(f"/work/views_{k:02d}.npy", views[2*k:2*k+2].reshape(16,3,64,64))
with open("/work/views_manifest.json","w") as f:
    json.dump(descriptions, f)
print("Fixed views:", len(views), "batches:", len(views)//2)
print(list(enumerate(descriptions)))

head = np.asarray(W["fc2_w"])
centered = head-head.mean(axis=0)
def cosine(a):
    n = a/np.linalg.norm(a,axis=1,keepdims=True)
    return n@n.T
np.set_printoptions(precision=3,suppress=True,linewidth=140)
print("Centered fc2 row cosines:\n", cosine(centered))
effective = centered @ np.asarray(W["fc1_w"])
print("Centered fc2 @ fc1 row cosines:\n", cosine(effective))
