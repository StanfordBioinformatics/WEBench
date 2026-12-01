# WHY: Aggregate EXECUTE measurements without running or fitting any network.
import numpy as np
from scipy.special import softmax
z = np.stack([np.load(f"/work/pass_{k}.npz")["source__outputs"]
              for k in range(1,19)])
p = softmax(z, axis=-1)
np.save("/work/grid_probabilities.npy", p)
np.set_printoptions(precision=4, suppress=True)
print("Per-photo means over the fixed grid:")
print(p.mean(axis=0))
print("Per-breed grid means:")
print(p.mean(axis=0).reshape(8,2,8).mean(axis=1))
print("Unflipped breed means:")
print(p[:9].mean(axis=0).reshape(8,2,8).mean(axis=1))
print("Flipped breed means:")
print(p[9:].mean(axis=0).reshape(8,2,8).mean(axis=1))
print("Breed argmax for each grid member:")
print(p.reshape(18,8,2,8).mean(axis=2).argmax(axis=-1))
