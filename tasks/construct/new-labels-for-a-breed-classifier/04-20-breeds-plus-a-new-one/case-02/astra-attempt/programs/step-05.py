# WHY: Write the final, explicitly specified weight-only design in the required submission schema.
import numpy as np
from pathlib import Path

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
D = np.load("/work/chosen_design.npz")

new_fc2_w = np.empty((21,128), dtype=np.float64)
new_fc2_b = np.empty(21, dtype=np.float64)
new_fc2_w[:20] = A
new_fc2_b[:20] = b
new_fc2_w[20] = D["geometric_weight"]
new_fc2_b[20] = float(D["base_bias"]) + np.log(20.0)

assert np.array_equal(new_fc2_w[:20], A)
assert np.array_equal(new_fc2_b[:20], b)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.abs(new_fc2_w).max() <= 1e6 and np.abs(new_fc2_b).max() <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
Path("/work/design.txt").write_text(
    "Original twenty rows preserved exactly.\n"
    "Analogy coefficients: Keeshond .75, Samoyed .45, American Bulldog -.20,\n"
    "Abyssinian .40, Russian Blue -.40, Leonberger .20, Newfoundland -.20.\n"
    "Center the source rows by their mean. Find the minimum-norm translation c\n"
    "making translated rows nonnegative and equal in norm. Translate the analogy,\n"
    "clip negative coordinates to zero, normalize to the common radius, and undo\n"
    "the translation and class centering. Novel bias = analogy bias + log(20).\n"
    "Only weight statistics and weight geometry were measured. No network executions,\n"
    "photograph tests, behavior fitting, or accuracy estimates were performed.\n"
)
print("Saved /work/answer.npz")
print("Shapes:",new_fc2_w.shape,new_fc2_b.shape)
print("Dtypes:",new_fc2_w.dtype,new_fc2_b.dtype)
print("Novel bias:",new_fc2_b[20])
print("Maximum absolute weight:",np.abs(new_fc2_w).max())
