# WHY: Inspect only supplied weights and selector metadata before constructing the analytic merge.
import numpy as np

selectors = np.asarray(W["selector_bits"]).reshape(-1)
print("selector_bits:", selectors)
for c in range(8):
    names = [f"net{c}_{k}" for k in ("W1", "b1", "Wo", "bo")]
    arrays = [np.asarray(W[name]) for name in names]
    assert all(np.isfinite(a).all() for a in arrays)
    print(c, "shapes:", [a.shape for a in arrays],
          "max_abs:", [float(np.max(np.abs(a))) for a in arrays],
          "output_bias:", arrays[-1].tolist())
