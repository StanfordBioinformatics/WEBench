# WHY: Produce final descriptive summaries from EXECUTE outputs only; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax

z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,51)])
q = softmax(z, axis=-1)
free = list(range(18)) + list(range(32,50))
m = q[free].mean(axis=0)
b = m.reshape(8,2,8).mean(axis=1)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("Interpolation-free mean, each photograph:\n", m)
print("Interpolation-free mean, each breed:\n", b)
print("Top units:", b.argmax(axis=1).tolist())
print("Fine translations, each breed:\n", q[40:50].mean(axis=0).reshape(8,2,8).mean(axis=1))
print("Unmodified photos only:\n", q[0].reshape(8,2,8).mean(axis=1))
for j in range(8):
    order = np.argsort(-b[j])
    print("Breed", j, "ranking:", [(int(u), round(float(b[j,u]),4)) for u in order])
np.savez("/work/measurement_summary.npz",
         logits=z, probabilities=q, interpolation_free_per_photo=m,
         interpolation_free_per_breed=b,
         original_per_breed=q[0].reshape(8,2,8).mean(axis=1))
