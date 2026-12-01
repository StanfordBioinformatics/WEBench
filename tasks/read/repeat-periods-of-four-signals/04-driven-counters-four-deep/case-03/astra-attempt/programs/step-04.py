# WHY: Verify the counter templates from coefficients, perform exact period arithmetic, and encode the analytically derived answer. No network is run.
import math
import numpy as np

z = np.load("/work/normalized_analysis.npz")
A, b, h = z["A"], z["b"], z["h0"]

def verify_row(i, terms, bias):
    expected = np.zeros(23)
    for j, value in terms.items():
        expected[j] = value
    assert np.array_equal(A[i], expected)
    assert b[i] == bias

def verify_clock(x, q):
    n = int(-A[q, q])
    verify_row(x, {x: 1, q: -n}, 1)
    verify_row(q, {x: 1, q: -n}, 3-n)
    assert h[q] == 0 and 0 <= h[x] <= n-2
    return n

def verify_event_counter(x, q, e):
    n = int(-A[q, q])
    verify_row(x, {x: 1, q: -n, e: 1}, 0)
    verify_row(q, {x: 1, q: -n, e: 1}, 1-n)
    assert h[q] == 0 and 0 <= h[x] < n
    return n

na = verify_clock(19, 16)
nb = verify_clock(20, 12)
moduli = [
    verify_event_counter(7, 10, 22),
    verify_event_counter(5, 3, 0),
    verify_event_counter(17, 9, 3),
    verify_event_counter(15, 13, 21),
]

# Verify reset decoders, pure delays, and binary coincidence gates.
verify_row(2, {16: na, 19: -1}, 0)
verify_row(11, {12: nb, 20: -1}, 0)
for target, source in [(14, 11), (1, 11), (6, 1), (18, 6), (8, 18)]:
    verify_row(target, {source: 1}, 0)
for target, left, right in [(22, 2, 12), (0, 10, 14),
                            (4, 10, 12), (21, 8, 9)]:
    verify_row(target, {left: 1, right: 1}, -1)

# Congruence compatibility for clock-A reset and clock-B terminal pulses.
phase_a = (-int(h[19])) % na
phase_b = (nb - 1 - int(h[20])) % nb
assert (phase_a - phase_b) % math.gcd(na, nb) == 0
base_period = math.lcm(na, nb)

# Relative to the clock-B terminal pulse:
# q10 has offset 2, q3 offset 4, q9 offset 5.
# u14 and u8 have offsets 2 and 5, respectively: cascade gates pass.
# u4 instead compares offsets 2 and 0, so it vanishes.
assert 2 % nb != 0

cascade_periods = []
p = base_period
for n in moduli:
    p *= n
    cascade_periods.append(p)
periods = [cascade_periods[3], cascade_periods[1], 1, cascade_periods[2]]

digits = np.array([[int(ch) for ch in f"{p:024d}"] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
assert np.all((digits >= 0) & (digits <= 9))
np.savez("/work/answer.npz", period_digits=digits)

print("Base periods:", na, nb)
print("Coincidence period:", base_period)
print("Counter moduli:", moduli)
print("Cascade periods:", cascade_periods)
print("Output periods:", periods)
for p in periods:
    print(f"{p:024d}")
