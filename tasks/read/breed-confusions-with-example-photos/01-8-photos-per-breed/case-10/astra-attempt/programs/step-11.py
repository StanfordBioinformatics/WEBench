# WHY: Compare measured probabilities and prepare fixed translations, without network evaluation or fitting.
import numpy as np
from scipy.special import softmax

orig = np.load("/work/original_probs.npy")
flogits = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                          for k in range(5, 9)], axis=0)
flip = softmax(flogits, axis=1).reshape(8, 8, 8)
np.save("/work/flip_probs.npy", flip)
paired = (orig + flip) / 2
np.save("/work/paired_probs.npy", paired)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(2027)
for j in range(8):
    draws = rng.integers(0, 8, size=(20000, 8))
    winners = paired[j][draws].mean(axis=1).argmax(axis=1)
    print(f"Breed {j}:")
    print(" original mean:", orig[j].mean(0))
    print(" flipped mean: ", flip[j].mean(0))
    print(" paired mean:  ", paired[j].mean(0))
    print(" photo-level bootstrap:", np.bincount(winners, minlength=8)/len(winners))

photos = np.asarray(W["photos"])
shifts = [(0, -4), (0, 4), (-4, 0), (4, 0)]
for j in range(8):
    x = photos[j*8:(j+1)*8]
    for t, (dy, dx) in enumerate(shifts):
        views = []
        for orient in [x, x[:, :, :, ::-1]]:
            padded = np.pad(orient, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
            views.append(padded[:, :, 4-dy:68-dy, 4-dx:68-dx])
        np.save(f"/work/shift_b{j}_t{t}.npy", np.concatenate(views, axis=0))
print("Prepared four fixed translations, each with 8 original-orientation and 8 flipped views per breed.")
