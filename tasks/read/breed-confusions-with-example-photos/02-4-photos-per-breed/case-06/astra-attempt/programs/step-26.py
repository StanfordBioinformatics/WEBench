# WHY: Descriptive analysis of saved EXECUTE results; transformed views are not
# treated as independent photographs, and no model or parameters are fitted.
import numpy as np
from scipy.special import softmax

view_ids = [0, 1, 2, 3, 4, 10, 11, 20, 21, 22, 23]
p = {}
for pair, v in enumerate(view_ids):
    logits = np.concatenate([
        np.load(f"/work/pass_{2*pair+b+1}.npz")["source__outputs"]
        for b in range(2)
    ])
    p[v] = softmax(logits, axis=1)
np.save("/work/executed_view_order.npy", np.array(view_ids))
labels = np.load("/work/photo_breed.npy")
np.set_printoptions(precision=4, suppress=True)
groups = {
    "original": [0],
    "original_and_flip": [0,1],
    "measured_translations": [2,3,4],
    "center56": [10,11],
    "center48": [20,21],
    "zoomout": [22,23],
    "all_measured_views": view_ids,
}
for name, views in groups.items():
    photo_mean = np.mean([p[v] for v in views], axis=0)
    means = np.array([photo_mean[labels == j].mean(axis=0) for j in range(8)])
    print("\n", name, "leaders:", means.argmax(axis=1))
    print(means)
print("\nPer-photo probabilities averaged over measured views:")
photo_mean = np.mean(list(p.values()), axis=0)
for j in [0,2,3,6,7]:
    print("Breed", j, "\n", photo_mean[labels == j])
