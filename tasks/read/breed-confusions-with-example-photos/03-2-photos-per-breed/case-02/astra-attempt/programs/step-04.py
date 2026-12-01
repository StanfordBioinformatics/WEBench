# WHY: Describe EXECUTE results and weight geometry; prepare predetermined, label-preserving views.
import numpy as np
from scipy.special import softmax
p = np.load("/work/pass_1.npz")
print("Saved result keys:", p.files)
z = p["source__outputs"]
q = softmax(z.astype(np.float64), axis=-1)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("Per-photo probabilities:\n", q)
print("Per-breed mean probabilities:\n", q.reshape(8,2,8).mean(1))
for name in ["fc2_w"]:
    a = np.asarray(W[name])
    print(name, "row norms:", np.linalg.norm(a, axis=1))
    print("Row cosine similarities:\n", a @ a.T / np.outer(np.linalg.norm(a,axis=1), np.linalg.norm(a,axis=1)))
print("fc2 biases:", W["fc2_b"])
photos = np.load("/work/photos.npy")
# All translations use edge padding; the schedule is fixed before measuring any of them.
schedule = []
for flip in [False, True]:
    for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4),(-4,-4),(-4,4),(4,-4),(4,4)]:
        if not flip and (dy,dx)==(0,0):
            continue
        v = photos[:,:,:,::-1] if flip else photos
        padded = np.pad(v, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
        out = padded[:,:,4-dy:68-dy,4-dx:68-dx].copy()
        k = len(schedule)+1
        np.save(f"/work/view_{k:02d}.npy", out)
        schedule.append((k,flip,dy,dx))
print("Fixed view schedule:", schedule)
np.save("/work/view_schedule.npy", np.array(schedule, dtype=np.int64))
