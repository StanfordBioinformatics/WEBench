# WHY: Summarize only recorded EXECUTE logits, with no network evaluation or fitted model.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=5, suppress=True, linewidth=170)
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,51)])
p = softmax(z.astype(np.float64), axis=-1)
np.save("/work/all_probabilities.npy",p)
families = {
    "Original photographs": [0],
    "Original and horizontal flip": [0,9],
    "Translation/flip grid": list(range(18)),
    "Photometric checks": list(range(38,50)),
    "All full-frame views": list(range(18))+list(range(38,50)),
    "Crops": list(range(18,38)),
}
for name, ids in families.items():
    m = p[ids].mean(0).reshape(8,2,8).mean(1)
    print("\n"+name)
    print(m)
    print("Winners:", m.argmax(1).tolist())
print("\nFull-frame means per original photograph:")
print(p[list(range(18))+list(range(38,50))].mean(0))
