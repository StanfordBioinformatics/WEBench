# WHY: Compute exact periods using clock congruences and event-counter moduli,
# then encode decimal digits. No network states or outputs are evaluated.
import math
import numpy as np

A, B, C = 310, 606, 711
phase_A = int(W["h0"][11] / 16)
phase_B = int(W["h0"][13] / 4)
phase_C = int(W["h0"][10] / 2)

end_A, zero_A = (A - 1 - phase_A) % A, (-phase_A) % A
end_B, zero_B = (B - 1 - phase_B) % B, (-phase_B) % B
end_C, zero_C = (C - 1 - phase_C) % C, (-phase_C) % C

# The first detector combines B's terminal pulse and C's zero pulse.
assert (end_B - zero_C) % math.gcd(B, C) == 0
P_BC = math.lcm(B, C)
P_348 = 348 * P_BC

# Detector and counter each add one delay. All selected events therefore
# have phase end_B + 2 modulo 2, independent of which event is selected.
g = math.gcd(A, P_348)
assert g == 2 and B % g == 0
counted_phase_mod_g = (end_B + 2) % g
assert end_A % g == counted_phase_mod_g
assert zero_A % g != counted_phase_mod_g

# The final independent detector combines B's zero pulse and C's terminal pulse.
assert (zero_B - end_C) % math.gcd(B, C) != 0

P_coincidence = math.lcm(A, P_348)
periods = [222 * P_coincidence, 642 * 222 * P_coincidence, 1, 1]

print("B/C coincidence period:", P_BC)
print("348-counter pulse period:", P_348)
print("A/counted-event coincidence period:", P_coincidence)
print("Exact output periods:", periods)

strings = [str(p).zfill(24) for p in periods]
assert all(len(s) == 24 for s in strings)
digits = np.array([[int(ch) for ch in s] for s in strings], dtype=np.float64)
assert digits.shape == (4, 24)
assert np.all((digits >= 0) & (digits <= 9))
np.savez("/work/answer.npz", period_digits=digits)
print("Encoded rows:")
print("\n".join(strings))
