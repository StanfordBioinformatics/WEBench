# WHY: Encode the analytically derived exact periods in the required float64 digit table.
import numpy as np
from math import lcm

base = lcm(522, 1432)
middle = 716 * base
outer = 1070 * lcm(middle, 1340)
periods = [outer, 1, 423 * outer, base]

digits = np.array([[int(d) for d in f"{p:024d}"] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
assert np.all((digits >= 0) & (digits <= 9) & (digits == np.floor(digits)))
np.savez("/work/answer.npz", period_digits=digits)
print("Saved /work/answer.npz")
print("Periods:", periods)
