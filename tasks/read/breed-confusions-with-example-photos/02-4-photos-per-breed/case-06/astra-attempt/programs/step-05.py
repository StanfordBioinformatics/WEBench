# WHY: Summarize EXECUTE logits and prepare predetermined image transformations.
# No network computation or fitting is performed here.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom

photos = np.load("/work/photos.npy")
labels = np.load("/work/photo_breed.npy")
outputs = []
for k in (1, 2):
    z = np.load(f"/work/pass_{k}.npz")
    print("Pass", k, "keys:", z.files)
    outputs.append(z["source__outputs"])
logits = np.concatenate(outputs)
p = softmax(logits, axis=1)
np.save("/work/base_probabilities.npy", p)
np.set_printoptions(precision=4, suppress=True)
for j in range(8):
    print("Breed", j, "individual probabilities:\n", p[labels == j])
    print("Mean:", p[labels == j].mean(axis=0))

head = np.asarray(W["fc2_w"])
norm = np.linalg.norm(head, axis=1)
print("Head row cosine similarities:\n", head @ head.T / np.outer(norm, norm))
print("Head row norms:", norm)
print("Head biases:", W["fc2_b"])

def resize(batch, size):
    return zoom(batch, (1, 1, size/batch.shape[2], size/batch.shape[3]),
                order=1, mode="nearest", prefilter=False)

views = [("identity", photos), ("flip", photos[:, :, :, ::-1])]
pad = np.pad(photos, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for dy, dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    shifted = pad[:, :, 4+dy:68+dy, 4+dx:68+dx]
    views.extend([(f"shift_{dy}_{dx}", shifted),
                  (f"shift_{dy}_{dx}_flip", shifted[:, :, :, ::-1])])
for y, x in [(4,4),(0,0),(0,8),(8,0),(8,8)]:
    cropped = resize(photos[:, :, y:y+56, x:x+56], 64)
    views.extend([(f"crop56_{y}_{x}", cropped),
                  (f"crop56_{y}_{x}_flip", cropped[:, :, :, ::-1])])
cropped = resize(photos[:, :, 8:56, 8:56], 64)
views.extend([("crop48_center", cropped), ("crop48_center_flip", cropped[:, :, :, ::-1])])
small = resize(photos, 56)
small = np.pad(small, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
views.extend([("zoomout56", small), ("zoomout56_flip", small[:, :, :, ::-1])])
mean = photos.mean(axis=(2,3), keepdims=True)
views.append(("contrast085", mean + 0.85*(photos-mean)))
assert len(views) == 25
for v, (name, batch) in enumerate(views):
    assert batch.shape == photos.shape and np.isfinite(batch).all()
    for b in range(2):
        np.save(f"/work/view_{v:02d}_{b}.npy",
                np.ascontiguousarray(batch[16*b:16*(b+1)]).reshape(16, -1))
np.save("/work/view_names.npy", np.array([name for name, _ in views]))
print("Predetermined views:", list(enumerate(name for name, _ in views)))
