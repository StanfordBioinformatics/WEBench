# WHY: Compute descriptive softmax averages from EXECUTE results only, separating
# original/translated views from resized crops; no network is run here.
import numpy as np
from scipy.special import softmax

z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"]
              for i in range(1,29)])
p = softmax(z, axis=-1)
for name, ids in [
    ("original and flip", list(range(2))),
    ("translations and originals", list(range(18))),
    ("56px crops", list(range(18,28))),
]:
    perphoto=p[ids].mean(0)
    print("\n",name)
    print("breed means:\n",np.round(perphoto.reshape(8,2,8).mean(1),3))
    if name == "56px crops":
        print("per-photo means:\n",np.round(perphoto,3))
np.save("/work/probabilities_through_28.npy",p)
