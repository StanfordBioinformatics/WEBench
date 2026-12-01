# WHY: Inspect and save the supplied weight tensors for weight-only reconstruction.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=160)
for k in ("W1", "b1", "W2", "b2", "W3", "b3",
          "out_scale", "weight_bound", "hidden_widths"):
    v = np.asarray(W[k])
    print(k, v.shape)
    print(v)
np.savez("/work/source_weights.npz", **{
    k: np.asarray(W[k]) for k in
    ("W1", "b1", "W2", "b2", "W3", "b3",
     "out_scale", "weight_bound", "hidden_widths")
})
