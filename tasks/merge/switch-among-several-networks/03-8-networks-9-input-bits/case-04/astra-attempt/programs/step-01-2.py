# WHY: Inspect supplied weights and selector metadata without evaluating any network.
import numpy as np

print("selector_bits:", np.asarray(W["selector_bits"]).reshape(-1))
for c in range(8):
    arrays = [np.asarray(W[f"net{c}_{k}"]) for k in ("W1", "b1", "Wo", "bo")]
    assert all(np.isfinite(a).all() for a in arrays)
    print(c, "shapes:", [a.shape for a in arrays],
          "max_abs:", [float(np.max(np.abs(a))) for a in arrays],
          "output_bias:", arrays[-1].tolist())
