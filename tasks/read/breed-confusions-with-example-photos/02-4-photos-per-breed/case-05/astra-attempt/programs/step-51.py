# WHY: Analyze saved EXECUTE logits using direct averages and photo-level
# resampling; no network is run and no parameters are fitted.
import numpy as np
from scipy.special import softmax
from itertools import product

L = []
for v in range(24):
    with np.load(f"/work/pass_{2*v+1}.npz") as a, np.load(f"/work/pass_{2*v+2}.npz") as b:
        L.append(np.concatenate([a["source__outputs"], b["source__outputs"]], axis=0))
L = np.stack(L)
P = softmax(L.astype(np.float64), axis=-1).reshape(24,8,4,8)
np.save("/work/panel_probs.npy", P)
np.set_printoptions(precision=4, suppress=True)

groups = {
    "original": [0],
    "original_and_flip": [0,1],
    "all_shifts_and_flips": list(range(18)),
    "all_crops": list(range(18,24)),
    "all_24_views": list(range(24)),
}
idx = np.array(list(product(range(4), repeat=4)))
for name, vs in groups.items():
    per_photo=P[vs].mean(axis=0)
    mean=per_photo.mean(axis=1)
    boot=per_photo[:,idx,:].mean(axis=2)
    freq=np.stack([np.bincount(np.argmax(boot[j],axis=-1),minlength=8)/len(idx) for j in range(8)])
    print("\n",name)
    print("mean probabilities:\n", mean)
    print("top units:",mean.argmax(axis=1))
    print("photo-bootstrap winner frequencies:\n",freq)

per_photo=P.mean(axis=0)
print("\nPer-photo probabilities, averaged across fixed views:")
for j in range(8):
    print("breed",j,"\n",per_photo[j])
print("\nTop unit for each view and breed:\n",P.mean(axis=2).argmax(axis=-1))
print("\nLeave-one-photo-out winners:")
for k in range(4):
    print("omit photo",k, per_photo[:,[i for i in range(4) if i!=k]].mean(axis=1).argmax(axis=1))
