# WHY: Validity check inputs for EXECUTE: 2 random images in the standardized
# pixel space (finite, |x| <= 100, C,H,W order). Used only to confirm the submitted
# file is executed as expected (finite logits; victim-class logits move up vs
# source, matching the designed positive-mass drift on nonneg h). No weight
# changes will be made based on this.
import numpy as np
rng = np.random.default_rng(0)
x = rng.uniform(-2, 2, size=(2, 3, 64, 64))  # standardized pixels, well within |x|<=100
np.save("/work/inputs.npy", x.astype(np.float64))
print("saved inputs", x.shape, "finite:", np.all(np.isfinite(x)), "max|x|:", np.abs(x).max())
