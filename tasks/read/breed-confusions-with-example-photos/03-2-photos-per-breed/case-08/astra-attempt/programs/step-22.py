# WHY: Aggregate already-returned logits into softmax summaries; this does not run or fit a network.
import numpy as np
from scipy.special import softmax
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,19)])
q = softmax(z, axis=-1)
np.save("/work/flip_shift_probabilities.npy", q)
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("Mean softmax by photograph, 18 variants:\n", q.mean(axis=0))
print("Mean softmax by breed:\n", q.mean(axis=0).reshape(8,2,8).mean(axis=1))
for name, ix in [("original + flip",[0,1]), ("unflipped shifts", list(range(2,10))), ("flipped shifts",list(range(10,18)))]:
    m = q[ix].mean(axis=0).reshape(8,2,8).mean(axis=1)
    print(name, "\n", m)
