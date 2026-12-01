# WHY: Compute descriptive breed-level means and exact four-photo bootstrap
# frequencies from EXECUTE results. No network is run and nothing is fitted.
import numpy as np
from scipy.special import softmax
from itertools import product

order = [0,1,2,3,4,10,11,20,21,22,23,5,6,7,8,9,12,13,14,15,16,17,18,19,24]
assert sorted(order) == list(range(25))
P = np.empty((25,32,8), dtype=np.float64)
for pair, v in enumerate(order):
    logits = np.concatenate([
        np.load(f"/work/pass_{2*pair+b+1}.npz")["source__outputs"]
        for b in range(2)
    ])
    P[v] = softmax(logits.astype(np.float64), axis=1)
np.save("/work/all_view_probabilities.npy", P)
np.save("/work/executed_view_order.npy", np.array(order))
labels = np.load("/work/photo_breed.npy")
resamples = np.array(list(product(range(4), repeat=4)))

groups = {
    "original": [0],
    "original_and_flip": [0,1],
    "original_flip_translations": list(range(10)),
    "crop56": list(range(10,20)),
    "crop48": [20,21],
    "zoomout": [22,23],
    "contrast": [24],
    "all25": list(range(25)),
}
np.set_printoptions(precision=4, suppress=True)
for name, ids in groups.items():
    per_photo = P[ids].mean(axis=0)
    means = np.array([per_photo[labels == j].mean(axis=0) for j in range(8)])
    boots = []
    for j in range(8):
        q = per_photo[labels == j]
        winners = q[resamples].mean(axis=1).argmax(axis=1)
        boots.append(np.bincount(winners, minlength=8)/len(resamples))
    boots = np.array(boots)
    print("\nGROUP:", name)
    print("Mean leaders:", means.argmax(axis=1))
    print("Means:\n", means)
    print("Bootstrap winner frequencies:\n", boots)
    np.save(f"/work/means_{name}.npy", means)
    np.save(f"/work/bootstrap_{name}.npy", boots)

print("\nAll-view, per-photo probabilities for uncertain breeds:")
q = P.mean(axis=0)
for j in [0,2,3,6,7]:
    print("Breed", j, "\n", q[labels == j])
