# WHY: Summarize the completed fixed-grid EXECUTE results without fitting or changing the network.
import numpy as np
from scipy.special import softmax

z = np.stack([
    np.concatenate([
        np.load(f"/work/pass_{2*v+1}.npz")["source__outputs"],
        np.load(f"/work/pass_{2*v+2}.npz")["source__outputs"]
    ]) for v in range(18)
])
p = softmax(z,axis=-1)
photo = p.mean(axis=0)
means = photo.reshape(8,4,8).mean(axis=1)
print("Original breed means:")
print(np.round(p[0].reshape(8,4,8).mean(axis=1),4))
print("18-view breed means:")
print(np.round(means,4))
print("18-view leading units:", means.argmax(axis=1).tolist())
print("Original+flip means:")
print(np.round(p[:2].mean(axis=0).reshape(8,4,8).mean(axis=1),4))
np.save("/work/grid_probs.npy",p)
np.save("/work/grid_breed_means.npy",means)
