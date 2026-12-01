# WHY: Descriptively summarize EXECUTE results; no network is evaluated or fitted.
import numpy as np
from scipy.special import softmax
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,19)])
p = softmax(z.astype(np.float64), axis=-1)
per_photo = p.mean(axis=0)
means = per_photo.reshape(8,2,8).mean(axis=1)
print("Flip/shift per-photo mean probabilities:\n", np.round(per_photo,3))
print("Per-breed means:\n", np.round(means,3))
print("Leading units:", means.argmax(axis=1).tolist())
print("Per-breed view-mean ranges for each unit:\n")
for j in range(8):
    a = p[:,2*j:2*j+2].mean(axis=1)
    print(j, "min", np.round(a.min(axis=0),3), "max", np.round(a.max(axis=0),3))
np.save("/work/flip_shift_probabilities.npy", p)
