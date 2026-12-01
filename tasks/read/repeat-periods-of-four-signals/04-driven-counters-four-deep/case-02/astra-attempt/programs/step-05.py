# WHY: Compute exact periods from the proved clock/counter structure, without running the network.
import math
import numpy as np

A, B, C, D, E, F = [
    int(-W["W"][i, i]) for i in [12, 15, 11, 4, 0, 6]
]
a_initial = int(W["h0"][13])
b_initial = int(W["h0"][7] / 2)
g = math.gcd(A, B)

# Clock-A terminal pulses and clock-B reset pulses have compatible phase classes.
assert (b_initial - a_initial - 1) % g == 0
assert 2 % A != 0  # C pulses cannot coincide with undelayed A pulses.

# The normalized initial event-counter counts lie below their thresholds.
for count, modulus in [
    (2 * W["h0"][20], C),
    (32 * W["h0"][19], D),
    (8 * W["h0"][14], E),
    (W["h0"][3] / 16, F),
]:
    assert float(count).is_integer() and 0 <= count < modulus

coincidence_period = math.lcm(A, B)
pC = coincidence_period * C
pD = pC * D
pE = pD * E
pF = pE * F
periods = [1, pF, pE, pD]

print("Clock periods:", A, B, "gcd:", g)
print("Coincidence period:", coincidence_period)
print("Counter pulse periods C,D,E,F:", pC, pD, pE, pF)
digits = np.array([[int(d) for d in f"{p:024d}"] for p in periods], dtype=np.float64)
assert digits.shape == (4, 24)
assert np.all((0 <= digits) & (digits <= 9))
np.savez("/work/answer.npz", period_digits=digits)
for j, p in enumerate(periods):
    print(f"output {j}: {p}; digits={p:024d}")
