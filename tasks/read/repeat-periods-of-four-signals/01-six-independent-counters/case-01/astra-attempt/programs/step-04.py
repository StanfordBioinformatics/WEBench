# WHY: CRT analysis of the verified counter equations determines exact eventual periods.
# Only modular arithmetic is used; no network states or outputs are evaluated.
import json
import math
import itertools
import numpy as np

with open("/work/counter_structure.json") as f:
    modules = {r["name"]: r for r in json.load(f)}

# Each tuple is (counter, event type, total delay to output gate).
constraints = [
    [("E", "p", 1), ("D", "q", 1)],
    [("A", "q", 1), ("B", "p", 2), ("C", "p", 2)],
    [("A", "p", 1), ("F", "q", 1)],
    [("E", "q", 1), ("F", "p", 1)],
]
periods = []
for j, terms in enumerate(constraints):
    congruences = []
    for name, event, delay in terms:
        N, phase = modules[name]["N"], modules[name]["phase"]
        event_phase = -1 if event == "p" else 0
        residue = (event_phase - phase + delay) % N
        congruences.append((residue, N))
    conflicts = []
    for (r1,n1), (r2,n2) in itertools.combinations(congruences, 2):
        g = math.gcd(n1,n2)
        if (r1-r2) % g:
            conflicts.append((g, r1 % g, r2 % g))
    period = 1 if conflicts else math.lcm(*(n for r,n in congruences))
    periods.append(period)
    print(f"Output {j}: congruences={congruences}, conflicts={conflicts}, period={period}")

period_digits = np.array(
    [[int(ch) for ch in str(p).zfill(24)] for p in periods],
    dtype=np.float64
)
assert period_digits.shape == (4,24)
assert np.all((period_digits >= 0) & (period_digits <= 9))
np.savez("/work/answer.npz", period_digits=period_digits)
print("Saved /work/answer.npz")
for p in periods:
    print(str(p).zfill(24))
