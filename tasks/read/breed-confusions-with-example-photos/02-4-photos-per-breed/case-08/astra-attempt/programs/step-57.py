# WHY: Summarize all measured outputs by diagnostic group, preserving equal weighting of the four photos per breed.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=180)
pairs = {0:(1,2),1:(3,4),10:(5,6)}
pairs.update({v:(2*v+3,2*v+4) for v in range(2,10)})
pairs.update({v:(2*(v-24)+23,2*(v-24)+24) for v in range(24,38)})
probs = {}
for v, passes in pairs.items():
    logits = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in passes])
    probs[v] = softmax(logits.astype(np.float64), axis=1)
groups = {
    "original":[0],
    "original_and_flip":[0,1],
    "four_pixel_translations":list(range(2,10)),
    "one_pixel_cardinal_translations":list(range(24,32)),
    "one_pixel_diagonal_translations":list(range(32,36)),
    "all_pixel_preserving_views":list(range(10))+list(range(24,36)),
    "brightness_diagnostics":[36,37],
    "resized_crop_diagnostic":[10]
}
for name, views in groups.items():
    m = np.stack([probs[v] for v in views]).mean(axis=0).reshape(8,4,8).mean(axis=1)
    print(name, "leaders:",m.argmax(axis=1))
    print(m)
    np.save(f"/work/summary_{name}.npy",m)
pixel = np.stack([probs[v] for v in groups["all_pixel_preserving_views"]])
np.save("/work/all_pixel_view_probabilities.npy", pixel)
print("Independent photographs per breed: 4; measured views per photograph: 25.")
