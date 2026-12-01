# WHY: Summarize EXECUTE outputs, inspect weights directly, and prepare fixed photo transformations.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom
import json

z = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in (1,2)])
p = softmax(z, axis=1)
labels = np.load("/work/photo_labels.npy").astype(int)
means = np.array([p[labels == j].mean(axis=0) for j in range(8)])
np.save("/work/original_probabilities.npy", p)
np.set_printoptions(precision=4, suppress=True)
print("Original breed-wise mean probabilities:\n", means)
print("Top units:", means.argmax(axis=1))
for j in range(8):
    print("Breed", j, "individual probabilities:\n", p[labels == j])

w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("Head biases:", b)
print("Head cosine matrix:\n", w @ w.T / np.outer(np.linalg.norm(w,axis=1),np.linalg.norm(w,axis=1)))
for a,c in [(3,0),(2,6),(4,7),(1,5)]:
    d = w[a]-w[c]
    print("Head difference",a,c,"range",d.min(),d.max(),"positive fraction",np.mean(d>0),"bias",b[a]-b[c])

x = np.load("/work/photos_original.npy")
views = [("original", x)]
views.append(("horizontal_flip", x[:,:,:,::-1].copy()))
for dy in (-4,0,4):
    for dx in (-4,0,4):
        if dy == dx == 0:
            continue
        padded = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
        translated = padded[:,:,4-dy:68-dy,4-dx:68-dx]
        views.append((f"shift_{dy}_{dx}", translated.copy()))
        views.append((f"shift_{dy}_{dx}_flip", translated[:,:,:,::-1].copy()))
for side in (60,56,52):
    start = (64-side)//2
    crop = x[:,:,start:start+side,start:start+side]
    resized = zoom(crop, (1,1,64/side,64/side), order=1, prefilter=False)
    views.append((f"center_crop_{side}", resized))
    views.append((f"center_crop_{side}_flip", resized[:,:,:,::-1].copy()))
manifest=[]
for v,(name,images) in enumerate(views):
    for half in range(2):
        file=f"/work/view_{v:02d}_{half}.npy"
        np.save(file, np.ascontiguousarray(images[16*half:16*(half+1)]))
        manifest.append({"view":v,"name":name,"half":half,"file":file})
with open("/work/view_manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
print("Prepared",len(views),"views:",[name for name,_ in views])
