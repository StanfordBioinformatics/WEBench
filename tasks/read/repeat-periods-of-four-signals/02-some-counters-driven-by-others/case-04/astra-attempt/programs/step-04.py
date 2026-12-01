# WHY: Compute exact periods using modular-clock invariants and gcd/lcm
# compatibility, not trajectory evaluation, then encode the answer.
import numpy as np
from math import gcd, lcm
from sympy import factorint

with np.load("/work/normalized_algebra.npz") as f:
    A, initial = f["A"], f["h0"]

def exact_int(v):
    n = int(v)
    assert v == n
    return n

MA = -exact_int(A[5, 11])
MB = -exact_int(A[8, 15])
MC = -exact_int(A[12, 17])
MD = -exact_int(A[14, 4])
ME = -exact_int(A[6, 16])
MF = -exact_int(A[7, 3])
aA, aB, aC, aD = [exact_int(initial[i]) for i in [5, 8, 12, 14]]
aE, aF = [exact_int(initial[i]) for i in [6, 7]]

# Check membership of the supplied constants in the counter invariants.
for modulus, offset, pulse_index in [
    (MA, aA, 11), (MB, aB, 15), (MC, aC, 17), (MD, aD, 4)
]:
    assert 0 <= offset < modulus
    assert initial[pulse_index] == int(offset == modulus - 1)
assert 0 <= aE < ME and initial[16] == 0
assert 0 <= aF < MF and initial[3] == 0

# For a base clock initialized at a:
# last-residue pulse phase = -a-1; zero-residue pulse phase = -a.
bc_compatible = ((-aB-1) - (-aC)) % gcd(MB, MC) == 0
ab_compatible = ((-aA-1) - (-aB)) % gcd(MA, MB) == 0

# The C-driven event counter carries every ME clock-C pulses.
# Its carry phase is -aC - MC*aE, modulo MC*ME.
period_E = MC * ME
phase_E = -aC - MC*aE
de_compatible = ((-aD-1) - phase_E) % gcd(MD, period_E) == 0

assert not bc_compatible
assert ab_compatible and de_compatible

period_AB = lcm(MA, MB)
periods = [
    1,
    lcm(MD, period_E),
    period_E,
    MF * period_AB,
]

print("Clock moduli:", [MA, MB, MC, MD])
print("Event-counter moduli:", [ME, MF])
print("BC gcd and compatibility:", gcd(MB, MC), bc_compatible)
print("AB gcd and compatibility:", gcd(MA, MB), ab_compatible)
print("DE gcd and compatibility:", gcd(MD, period_E), de_compatible)
print("AB coincidence period:", period_AB)
print("Output periods:", periods)
print("Prime factorizations:", [factorint(p) for p in periods])

# A nonempty singleton residue class has its modulus as its least period.
# Each nonconstant output is an affine, nonzero-slope transform of such a
# pulse sequence, so these are minimal periods, not merely upper bounds.
digits = np.array([[float(d) for d in f"{p:024d}"] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
np.savez("/work/answer.npz", period_digits=digits)
print("Digit rows:")
for p in periods:
    print(f"{p:024d}")
