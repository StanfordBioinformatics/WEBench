# WHY: Encode the periods derived by exact counter/congruence analysis in the required submission format.
import json
import numpy as np

with open("/work/period_analysis.json") as f:
    periods = json.load(f)["periods"]

strings = [f"{p:024d}" for p in periods]
assert all(len(s) == 24 for s in strings)
digits = np.array([[int(ch) for ch in s] for s in strings], dtype=np.float64)
assert digits.shape == (4, 24)
assert all(int("".join(str(int(d)) for d in row)) == p
           for row, p in zip(digits, periods))
np.savez("/work/answer.npz", period_digits=digits)
for j, s in enumerate(strings):
    print(j, s)
