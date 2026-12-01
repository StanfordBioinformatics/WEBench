# WHY: Encode the analytically derived exact periods in the required digit table.
import json
import numpy as np

with open("/work/period_derivation.json") as f:
    periods = json.load(f)["periods"]
rows = [f"{p:024d}" for p in periods]
assert all(len(row) == 24 for row in rows)
period_digits = np.array([[int(d) for d in row] for row in rows], dtype=np.float64)
assert period_digits.shape == (4,24)
assert np.all((period_digits >= 0) & (period_digits <= 9))
np.savez("/work/answer.npz", period_digits=period_digits)
for j,row in enumerate(rows):
    print(j,row)
