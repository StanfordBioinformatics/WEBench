# WHY: Summarize measured logits and prepare a fixed augmentation suite.
# No network is evaluated here, and transformations are not selected by their outputs.
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import softmax

r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
z = r["source__outputs"]
print("Original softmax probabilities:\n", np.round(softmax(z, axis=-1), 3))

photos = np.load("/work/supplied_photos.npy")
variants, descriptions, families = [], [], []

def crop_resize(x, size, fy, fx):
    oy = int(round((64-size)*fy))
    ox = int(round((64-size)*fx))
    yy, xx = np.meshgrid(np.linspace(oy, oy+size-1, 64),
                         np.linspace(ox, ox+size-1, 64), indexing="ij")
    return np.stack([map_coordinates(c, [yy, xx], order=1, mode="nearest")
                     for c in x]).astype(np.float32)

# 18 translated/flipped views, with reflection padding.
for dy in (-6, 0, 6):
    for dx in (-6, 0, 6):
        for flip in (False, True):
            views = []
            for x in photos:
                y = np.pad(x, ((0,0),(6,6),(6,6)), mode="reflect")
                y = y[:, 6+dy:70+dy, 6+dx:70+dx]
                views.append(y[:, :, ::-1] if flip else y)
            variants.append(np.stack(views))
            descriptions.append(f"shift dy={dy} dx={dx} flip={flip}")
            families.append("shift")

# 54 fixed crops: three scales, nine locations, both orientations.
for size in (56, 48, 40):
    for fy in (0., .5, 1.):
        for fx in (0., .5, 1.):
            for flip in (False, True):
                views = []
                for x in photos:
                    y = crop_resize(x, size, fy, fx)
                    views.append(y[:, :, ::-1] if flip else y)
                variants.append(np.stack(views))
                descriptions.append(f"crop size={size} fy={fy} fx={fx} flip={flip}")
                families.append(f"crop{size}")

# 24 mild photometric views, original framing or centered 48-pixel crop.
for size in (64, 48):
    for kind, value in (("brightness",-.16), ("brightness",.16),
                        ("contrast",.9), ("contrast",1.1),
                        ("saturation",.8), ("saturation",1.2)):
        for flip in (False, True):
            views = []
            for x in photos:
                y = x.copy() if size == 64 else crop_resize(x, size, .5, .5)
                if kind == "brightness":
                    y = y + value
                elif kind == "contrast":
                    y = y * value
                else:
                    gray = (.299*y[0] + .587*y[1] + .114*y[2])[None]
                    y = gray + value*(y-gray)
                y = np.clip(y, -2., 2.).astype(np.float32)
                views.append(y[:, :, ::-1] if flip else y)
            variants.append(np.stack(views))
            descriptions.append(f"photo size={size} {kind}={value} flip={flip}")
            families.append(f"photo{size}")

v = np.stack(variants).astype(np.float32)
assert v.shape == (96, 8, 3, 64, 64)
for b in range(48):
    np.save(f"/work/views_{b:02d}.npy", v[2*b:2*b+2].reshape(16,3,64,64))
np.savez("/work/view_metadata.npz", descriptions=np.array(descriptions),
         families=np.array(families))
print("Prepared 48 batches of 16 inputs; 96 fixed views per photograph.")
