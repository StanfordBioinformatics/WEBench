# WHY: Generate validation inputs without evaluating networks or changing weights.
import numpy as np
from scipy.optimize import linprog
lo, hi = W["box_lo"], W["box_hi"]
rng = np.random.default_rng(20260423)
np.save("/work/random_inputs.npy", rng.uniform(lo, hi, size=(8, 5)))

witnesses = []
for i in [0, 3, 4, 5, 6, 7, 9, 12]:
    result = linprog(
        np.zeros(5),
        A_eq=W["src_W1"][i:i+1],
        b_eq=-W["src_b1"][i:i+1],
        bounds=list(zip(lo, hi)),
        method="highs",
    )
    assert result.success
    witnesses.append(result.x)
np.save("/work/boundary_inputs.npy", np.asarray(witnesses, dtype=np.float64))
print("Saved 8 random inputs and 8 feasible activation-hyperplane witnesses.")
