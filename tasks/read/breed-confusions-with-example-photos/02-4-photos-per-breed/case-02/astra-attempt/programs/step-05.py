# WHY: Summarize EXECUTE logits and prepare a fixed augmentation set without running a network.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom

z = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in (1, 2)])
p = softmax(z, axis=1)
np.save("/work/original_probabilities.npy", p)
print("Original mean probabilities by breed:")
print(np.round(p.reshape(8,4,8).mean(1),4))
print("Individual top units:", np.argmax(p,axis=1).reshape(8,4))
print("Individual probabilities:")
for j in range(8):
    print(j, np.round(p[j*4:j*4+4],3))

x = np.load("/work/photos.npy")
views = [x]
names = ["original"]
views.append(x[:,:,:,::-1].copy())
names.append("horizontal_flip")
pad = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for dy in (-4,0,4):
    for dx in (-4,0,4):
        if dy == 0 and dx == 0:
            continue
        shifted = pad[:,:,4+dy:68+dy,4+dx:68+dx]
        for flip in (False, True):
            views.append(shifted[:,:,:,::-1].copy() if flip else shifted.copy())
            names.append(f"shift_{dy}_{dx}_flip{int(flip)}")
for size in (60,56):
    start = (64-size)//2
    crop = x[:,:,start:start+size,start:start+size]
    resized = zoom(crop, (1,1,64/size,64/size), order=1, prefilter=False)
    for flip in (False,True):
        views.append(resized[:,:,:,::-1].copy() if flip else resized.copy())
        names.append(f"crop{size}_flip{int(flip)}")
for v in range(1,len(views)):
    for b in range(2):
        np.save(f"/work/view_{v:02d}_batch{b}.npy", views[v][b*16:(b+1)*16])
np.save("/work/view_names.npy", np.array(names))
print("Fixed views:", list(enumerate(names)))
