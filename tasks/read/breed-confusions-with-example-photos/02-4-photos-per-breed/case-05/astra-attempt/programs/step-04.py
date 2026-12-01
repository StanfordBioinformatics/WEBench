# WHY: Summarize EXECUTE results and prepare fixed input transformations,
# without computing any network activations or fitting anything.
import numpy as np
from scipy.special import softmax

def outputs(path):
    with np.load(path) as z:
        print(path, z.files)
        return z["source__outputs"].copy()

logits = np.concatenate([outputs("/work/pass_1.npz"), outputs("/work/pass_2.npz")])
p = softmax(logits.astype(np.float64), axis=1)
np.save("/work/baseline_probs.npy", p)
np.set_printoptions(precision=4, suppress=True)
print("Baseline mean softmax, rows = breeds:")
print(p.reshape(8,4,8).mean(axis=1))
print("Individual photograph probabilities:")
for j in range(8):
    print("breed", j, p[4*j:4*j+4])

x = np.asarray(W["photos"], dtype=np.float32)
views = [x.copy(), x[:,:,:,::-1].copy()]
names = ["original", "horizontal_flip"]
for dy in [-4,0,4]:
    for dx in [-4,0,4]:
        if dy == dx == 0:
            continue
        padded = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
        shifted = padded[:,:,4+dy:68+dy,4+dx:68+dx]
        views += [shifted.copy(), shifted[:,:,:,::-1].copy()]
        names += [f"shift_{dy}_{dx}", f"shift_{dy}_{dx}_flip"]

def resize64(a):
    n = a.shape[-1]
    c = (np.arange(64)+0.5)*n/64-0.5
    c = np.clip(c, 0, n-1)
    lo = np.floor(c).astype(int)
    hi = np.minimum(lo+1, n-1)
    w = (c-lo).astype(np.float32)
    b = a[:,:,lo,:]*(1-w)[None,None,:,None]+a[:,:,hi,:]*w[None,None,:,None]
    return b[:,:,:,lo]*(1-w)[None,None,None,:]+b[:,:,:,hi]*w[None,None,None,:]

for size in [60,56,48]:
    start=(64-size)//2
    crop=resize64(x[:,:,start:start+size,start:start+size])
    views += [crop.copy(),crop[:,:,:,::-1].copy()]
    names += [f"center_crop_{size}",f"center_crop_{size}_flip"]

assert len(views)==24
for v in range(1,24):
    np.save(f"/work/view_{v:02d}_a.npy", views[v][:16])
    np.save(f"/work/view_{v:02d}_b.npy", views[v][16:])
np.save("/work/view_names.npy", np.array(names))
print("Fixed panel:", list(enumerate(names)))
