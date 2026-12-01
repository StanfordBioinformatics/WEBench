# WHY: Summarize saved EXECUTE logits by photo, breed, and transformation family without fitting anything.
import numpy as np
from scipy.special import softmax
names = ["Abyssinian","Bengal","Chihuahua","Egyptian Mau",
         "Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"]
              for i in range(1,51)])
p = softmax(z.astype(np.float64), axis=-1)
groups = {
    "original": [0],
    "original_and_flip": [0,1],
    "four_pixel_grid": list(range(18)),
    "sub_stride_grid": [0,1] + list(range(20,50)),
    "all_flip_shift": list(range(18)) + list(range(20,50)),
    "crop_diagnostic": [18,19],
}
summaries = {}
for name, inds in groups.items():
    pp = p[inds].mean(axis=0)
    means = pp.reshape(8,2,8).mean(axis=1)
    summaries[name] = means
    print("\n", name)
    print(np.round(means,4))
    print("leading units:", means.argmax(axis=1).tolist())
pp = p[groups["all_flip_shift"]].mean(axis=0)
print("\nIndividual-photo flip/shift means:")
for j, name in enumerate(names):
    print(name, np.round(pp[2*j:2*j+2],4))
np.savez("/work/measurement_summary.npz", **summaries, per_photo=pp)
