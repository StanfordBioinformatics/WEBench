# WHY: Prepare predetermined photo augmentations and analyze weights/results without
# running a network, fitting parameters, or selecting augmentations by their scores.
import numpy as np
from scipy.ndimage import zoom
from scipy.special import softmax

p = np.load("/work/supplied_photos.npy")
r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
logits = r[r.files[0]]
print("Baseline probabilities:\n", np.round(softmax(logits, axis=-1), 3))

for name, a in [
    ("fc2 row cosine", np.asarray(W["fc2_w"])),
    ("fc2@fc1 row cosine", np.asarray(W["fc2_w"]) @ np.asarray(W["fc1_w"]))
]:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    print(name, "\n", np.round(a @ a.T, 3))
print("fc2 bias:", np.round(W["fc2_b"], 3))

def resize(x, n=64):
    return zoom(x, (1, n/x.shape[1], n/x.shape[2]), order=1,
                prefilter=False).astype(np.float32)

variants, descriptions = [], []
def add(xs, desc):
    variants.append(np.asarray(xs, dtype=np.float32))
    descriptions.append(desc)

# 16 full-frame variants: reflections and edge-padded shifts.
for dy, dx in [(0,0),(-3,0),(3,0),(0,-3),(0,3),(-3,-3),(3,3),(-3,3)]:
    for flip in [False, True]:
        xs = []
        for x in p:
            z = x[:,:,::-1] if flip else x
            z = np.pad(z, ((0,0),(4,4),(4,4)), mode="edge")
            xs.append(z[:,4+dy:68+dy,4+dx:68+dx])
        add(xs, f"shift {dy},{dx}; flip {flip}")

# 40 crops: five conventional positions at four scales, each mirrored.
for size in [60,56,48,40]:
    gap = 64-size
    for yy, xx in [(gap//2,gap//2),(0,0),(0,gap),(gap,0),(gap,gap)]:
        for flip in [False,True]:
            xs = [resize(x[:,yy:yy+size,xx:xx+size]) for x in p]
            if flip: xs = [x[:,:,::-1] for x in xs]
            add(xs, f"crop {size} at {yy},{xx}; flip {flip}")

# 16 moderate photometric variants, full-frame and mirrored.
rgb = (p+2)/4
for brightness, contrast, saturation in [
    (0.85,1,1),(1.15,1,1),(1,0.8,1),(1,1.2,1),
    (1,1,0.65),(1,1,1.25),(0.9,0.9,0.85),(1.1,1.1,1.1)]:
    grey = np.sum(rgb*np.array([0.299,0.587,0.114])[None,:,None,None],
                  axis=1,keepdims=True)
    z = grey+saturation*(rgb-grey)
    z = ((z-0.5)*contrast+0.5)*brightness
    z = np.clip(z,0,1)*4-2
    for flip in [False,True]:
        add(z[:,:,:,::-1] if flip else z,
            f"photometric b={brightness},c={contrast},s={saturation}; flip {flip}")

# 16 slightly reduced views with edge padding.
for size in [60,56,52,48]:
    for offset in [-2,2]:
        for flip in [False,True]:
            xs = []
            for x in p:
                z = resize(x,size)
                before = (64-size)//2
                z = np.pad(z,((0,0),(before+offset,64-size-before-offset),
                              (before,64-size-before)),mode="edge")
                xs.append(z[:,:,::-1] if flip else z)
            add(xs, f"zoomout {size}, offset {offset}; flip {flip}")

# 8 moderate aspect-ratio crops, mirrored.
for height,width in [(64,56),(56,64),(64,48),(48,64)]:
    yy,xx=(64-height)//2,(64-width)//2
    xs=[zoom(x[:,yy:yy+height,xx:xx+width],
             (1,64/height,64/width),order=1,prefilter=False) for x in p]
    for flip in [False,True]:
        add([x[:,:,::-1] for x in xs] if flip else xs,
            f"aspect {height},{width}; flip {flip}")

v=np.stack(variants)
assert v.shape == (96,8,3,64,64)
np.save("/work/augmentation_plan.npy", np.array(descriptions))
for b in range(48):
    np.save(f"/work/aug_{b:02d}.npy", v[2*b:2*b+2].reshape(16,3,64,64))
print("Saved 48 fixed batches. Descriptions:", descriptions[:16])
