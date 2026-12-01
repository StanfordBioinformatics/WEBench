# WHY: Inspect supplied weights and the permutation structure; this uses weights only.
import numpy as np
np.set_printoptions(linewidth=240, precision=6, suppress=True)
print("keys", list(W.keys()))
for name in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    a = np.asarray(W[name])
    print(name, a.shape)
    if name != "gens":
        print(a)
    else:
        for p in a:
            print("permutation row argmax:", np.argmax(p,axis=1))
np.savez("/work/given.npz", **{k: np.asarray(v) for k,v in W.items()})
