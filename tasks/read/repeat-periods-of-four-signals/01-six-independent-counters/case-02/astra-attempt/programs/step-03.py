# WHY: Determine event-congruence compatibility analytically and encode the exact periods; no network trajectory is evaluated.
import json
import math
import itertools
import numpy as np

with open("/work/counter_structure.json") as f:
    counters = json.load(f)

# Formal delays from each counter's event R to each readout gate.
event_delays = [
    {"A": 2, "B": 1},
    {"C": 2, "E": 2, "F": 2},
    {"B": 2, "C": 1},
    {"D": 2, "A": 1},
]

periods = []
proof = []
for j, delays in enumerate(event_delays):
    congruences = {
        label: (delay - 1 - counters[label]["initial_phase"],
                counters[label]["modulus"])
        for label, delay in delays.items()
    }
    compatible = True
    checks = []
    for a, b in itertools.combinations(congruences, 2):
        ra, pa = congruences[a]
        rb, pb = congruences[b]
        g = math.gcd(pa, pb)
        remainder = (ra - rb) % g
        checks.append({"pair": [a,b], "gcd": g, "difference_mod_gcd": remainder})
        compatible &= (remainder == 0)

    combined_modulus = math.lcm(*(p for _, p in congruences.values()))
    period = combined_modulus if compatible else 1
    periods.append(period)
    proof.append({"output": j, "checks": checks,
                  "compatible": compatible, "period": period})
    print(f"Output {j}: {checks}; exact period = {period}")

# A compatible intersection is exactly one residue class modulo the lcm.
# Its nonconstant indicator has that lcm as its smallest eventual period.
# An incompatible intersection is empty and has eventual period 1.
assert all(1 <= p < 10**24 for p in periods)
strings = [str(p).zfill(24) for p in periods]
digits = np.array([[int(ch) for ch in text] for text in strings], dtype=np.float64)
assert digits.shape == (4, 24)
np.savez("/work/answer.npz", period_digits=digits)

with open("/work/period_proof.json", "w") as f:
    json.dump(proof, f, indent=2)
print("Digit rows:")
print("\n".join(strings))
