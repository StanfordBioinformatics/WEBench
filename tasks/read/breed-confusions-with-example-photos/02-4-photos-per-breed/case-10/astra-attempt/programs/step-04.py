# WHY: Summarize measured logits and prepare fixed, label-preserving input transformations; no network is run here.
import numpy as np
from scipy.special import softmax

logits = np.concatenate([
    np.load("/work/pass_1.npz")["source__outputs"],
    np.load("/work/pass_2.npz")["source__outputs"]
])
p = softmax(logits, axis=1)
np.save("/work/original_probabilities.npy", p)
names = ["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
np.set_printoptions(precision=4, suppress=True)
for j, name in enumerate(names):
    q = p[j*4:j*4+4]
    print(j, name, "\n per-photo probabilities:\n", q,
          "\n mean:", q.mean(0), "winner:", q.mean(0).argmax())

photos = np.asarray(W["photos"])
plan = []
for dy in [-4, 0, 4]:
    for dx in [-4, 0, 4]:
        for flip in [False, True]:
            if dy == 0 and dx == 0 and not flip:
                continue
            x = photos[..., ::-1] if flip else photos
            z = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
            z = z[:, :, 4+dy:68+dy, 4+dx:68+dx]
            k = len(plan)
            for half in range(2):
                np.save(f"/work/view_{k:02d}_{half}.npy", z[16*half:16*(half+1)])
            plan.append((dy, dx, flip))
np.save("/work/view_plan.npy", np.asarray(plan, dtype=int))
print("Fixed view plan:", list(enumerate(plan)))
