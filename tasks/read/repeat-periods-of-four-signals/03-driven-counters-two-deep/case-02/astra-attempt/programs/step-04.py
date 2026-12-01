# WHY: Compute exact periods from counter moduli and congruence compatibility, without executing the network.
import math
import numpy as np
import sympy as sp

def exact_int(x):
    n = int(x)
    assert x == n
    return n

mA = exact_int(-W["W"][15,15])
mB = exact_int(-W["W"][9,9])
mC = exact_int(-W["W"][7,7])
mD = exact_int(-W["W"][6,6])
mE = exact_int(-W["W"][1,1])
mF = exact_int(-W["W"][11,11])
a0 = exact_int(W["h0"][0])
b0 = exact_int(16 * W["h0"][4])

assert math.gcd(mA, mC) == 1
base_coincidence_period = math.lcm(mA, mC)
d_carry_period = mD * base_coincidence_period
common_divisor = math.gcd(d_carry_period, mB)

# Symbolic timing relations:
# g_D is delayed one tick from (a_top AND c_zero).
# d_carry is delayed one further tick from selected g_D events.
d_residue = (1 - a0) % common_divisor
b_top_residue = (-1 - b0) % common_divisor
b_zero_residue = (-b0) % common_divisor
assert d_residue == b_top_residue
assert d_residue != b_zero_residue

e_input_period = math.lcm(d_carry_period, mB)
periods = [
    mF * mE * e_input_period,
    mE * e_input_period,
    1,
    base_coincidence_period,
]
print("Moduli:", (mA, mB, mC, mD, mE, mF))
print("Base coincidence period:", base_coincidence_period)
print("D carry period:", d_carry_period)
print("Compatibility modulus and residues:",
      common_divisor, d_residue, b_top_residue, b_zero_residue)
print("E input period:", e_input_period)
for j, p in enumerate(periods):
    assert 1 <= p < 10**24
    print(f"Output {j}: period={p}; factors={sp.factorint(p)}; digits={p:024d}")

period_digits = np.array(
    [[float(digit) for digit in f"{p:024d}"] for p in periods],
    dtype=np.float64,
)
assert period_digits.shape == (4,24)
np.savez("/work/answer.npz", period_digits=period_digits)
