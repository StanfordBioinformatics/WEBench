# WHY: Summarize all completed measurements by their predeclared transformation family.
import numpy as np
from scipy.special import softmax
z = np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
                    for p in range(2,50)], axis=0)
q = softmax(z, axis=-1)
meta = np.load("/work/view_metadata.npz")
families = meta["families"]
for family in ("shift","crop56","crop48","crop40","photo64","photo48"):
    a = q[families == family].mean(axis=0)
    print(family, "mean probabilities:\n", np.round(a,3))
    print("Top units:", a.argmax(axis=1))
np.savez("/work/evidence_summary.npz",
         original_probabilities=softmax(np.load("/work/pass_1.npz")["source__outputs"],axis=-1),
         view_probabilities=q, families=families)
print("Measured 8 original inputs plus 768 fixed augmented inputs in 49 passes.")
