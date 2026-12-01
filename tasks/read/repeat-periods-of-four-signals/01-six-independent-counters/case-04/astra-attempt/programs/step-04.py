# WHY: Certify the coincidence-gate equations, solve their congruence compatibility,
# and encode the resulting exact periods. No network trajectory is evaluated.
import json
import math
import itertools
import numpy as np
import sympy as sp

def Q(x):
    return sp.Rational(float(x))

with open("/work/counter_certificate.json") as inp:
    records = json.load(inp)
by_name = {r["name"]: r for r in records}

# Symbolic event descriptions: (amplitude, [(counter, time delay), ...]).
events = {}
for r in records:
    events[r["f"]] = (sp.Rational(r["sf"]), [(r["name"], 0)])
    events[r["p"]] = (sp.Rational(r["spulse"]), [(r["name"], 1)])

A = W["W"]
for unit in [13, 17, 19, 2, 0]:
    parents = list(map(int, np.flatnonzero(A[unit])))
    assert len(parents) == 2
    assert all(p in events for p in parents)
    contributions = [Q(A[unit,p]) * events[p][0] for p in parents]
    amp = contributions[0]
    assert amp > 0 and all(v == amp for v in contributions)
    assert Q(W["b"][unit]) == -amp
    predicates = [(name, delay+1)
                  for p in parents for name, delay in events[p][1]]
    events[unit] = (amp, predicates)
    print(f"gate {unit}: amplitude {amp}; AND of delayed events {predicates}")

periods = []
certificate = []
for j in range(4):
    support = list(map(int, np.flatnonzero(W["V"][j])))
    assert len(support) == 1
    unit = support[0]
    assert unit in events
    assert Q(W["V"][j,unit]) * events[unit][0] != 0

    congruences = []
    for name, delay in events[unit][1]:
        r = by_name[name]
        congruences.append((name,
                            (r["end_event_residue"] + delay) % r["N"],
                            r["N"]))
    compatible = True
    pair_checks = []
    for (n1,r1,m1), (n2,r2,m2) in itertools.combinations(congruences, 2):
        g = math.gcd(m1,m2)
        remainder = (r1-r2) % g
        pair_checks.append((n1,n2,g,remainder))
        compatible &= remainder == 0

    period = math.lcm(*(m for _,_,m in congruences)) if compatible else 1
    periods.append(period)
    certificate.append(dict(output=j, congruences=congruences,
                            gcd_checks=pair_checks,
                            compatible=bool(compatible), period=period))
    print(f"output {j}: congruences={congruences}")
    print(f"  pairwise (counters, gcd, residue difference mod gcd): {pair_checks}")
    print(f"  exact eventual period = {period}")

# A nonempty intersection is a single residue class modulo the LCM.
# Its indicator has that minimal period; an empty intersection is constant.
digits = np.array([[int(ch) for ch in str(p).zfill(24)] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4,24)
assert np.all((digits >= 0) & (digits <= 9))
np.savez("/work/answer.npz", period_digits=digits)
with open("/work/period_certificate.json", "w") as out:
    json.dump(certificate, out, indent=2)

print("Periods:", periods)
print("Digit rows:")
for row in digits:
    print("".join(map(str, row.astype(int))))
