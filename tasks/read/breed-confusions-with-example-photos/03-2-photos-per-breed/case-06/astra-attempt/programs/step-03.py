# WHY: Summarize measured logits and prepare a fixed, non-optimized augmentation panel for EXECUTE.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom
from pathlib import Path

r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
logits = r["source__outputs"]
p = softmax(logits.astype(np.float64), axis=1)
np.save("/work/original_probabilities.npy", p)
np.set_printoptions(precision=4, suppress=True)
print("Per-photo probabilities:\n", p)
print("Per-breed mean probabilities:\n", p.reshape(8,2,8).mean(axis=1))

x = np.load("/work/supplied_photos.npy")
out = Path("/work/views")
out.mkdir(exist_ok=True)
views = []
def save(name, y):
    fn = out / (name + ".npy")
    np.save(fn, np.asarray(y, dtype=np.float32))
    views.append((name, str(fn)))
# 18 views: original/flip, and eight reflection-padded shifts, with/without flip.
for flip in (False, True):
    base = x[..., ::-1] if flip else x
    padded = np.pad(base, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
    for dy in (-4,0,4):
        for dx in (-4,0,4):
            if not flip and dy == 0 and dx == 0:
                continue  # already measured in pass 1
            save(f"shift_f{int(flip)}_y{dy}_x{dx}",
                 padded[:,:,4-dy:68-dy,4-dx:68-dx])
# 20 views: five preselected crops at each of two sizes, with/without flip.
for size in (56,48):
    d = 64-size
    for loc,(top,left) in enumerate(((0,0),(0,d),(d,0),(d,d),(d//2,d//2))):
        crop = x[:,:,top:top+size,left:left+size]
        resized = zoom(crop, (1,1,64/size,64/size), order=1, prefilter=False)
        for flip in (False,True):
            save(f"crop{size}_loc{loc}_f{int(flip)}", resized[...,::-1] if flip else resized)
# 12 views: six mild photometric changes, with/without flip.
gray = (x * np.array([0.299,0.587,0.114],np.float32)[None,:,None,None]).sum(axis=1,keepdims=True)
color_views = [
    ("brightminus",x-0.2), ("brightplus",x+0.2),
    ("contrast85",0.85*x), ("contrast115",1.15*x),
    ("saturation85",gray+0.85*(x-gray)), ("saturation115",gray+1.15*(x-gray))
]
for name, y in color_views:
    y = np.clip(y,-2,2)
    for flip in (False,True):
        save(f"{name}_f{int(flip)}", y[...,::-1] if flip else y)
np.savez("/work/view_manifest.npz",
         names=np.array([v[0] for v in views]),
         paths=np.array([v[1] for v in views]))
print("Prepared", len(views), "additional batches.")
print("\n".join(f"{i+2}: {name}  {path}" for i,(name,path) in enumerate(views)))
