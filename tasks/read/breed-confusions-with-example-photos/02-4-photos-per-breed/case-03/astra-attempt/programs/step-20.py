# WHY: Compute descriptive breed means and per-photo variability from completed EXECUTE measurements.
import numpy as np
from scipy.special import softmax

z = []
for v in range(8):
    z.append(np.concatenate([
        np.load(f"/work/pass_{2*v+1}.npz")["source__outputs"],
        np.load(f"/work/pass_{2*v+2}.npz")["source__outputs"]
    ]))
p = softmax(np.stack(z), axis=-1)
photo_means = p.mean(axis=0)
breed_means = photo_means.reshape(8,4,8).mean(axis=1)
print("Eight-view breed means:")
print(np.round(breed_means,4))
print("Per-photo averages for Chihuahua, Egyptian Mau and Maine Coon:")
for j in (2,3,5):
    print(j, np.round(photo_means[4*j:4*j+4],3))
print("Winners for each view, by breed:")
print(p.reshape(8,8,4,8).mean(axis=2).argmax(axis=-1))
np.save("/work/eight_view_photo_means.npy", photo_means)
