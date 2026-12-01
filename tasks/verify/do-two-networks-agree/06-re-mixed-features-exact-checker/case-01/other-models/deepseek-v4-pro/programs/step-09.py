# WHY: Check if the scaling factors between matching neurons are dyadic rationals (exactly representable as float64).
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']
A_b1 = W['A_b1']
B_W1 = W['B_W1']
B_b1 = W['B_b1']

def find_scaling(v1, v2):
    # v1, v2 are 1D arrays. Return s such that v2 = s * v1, or None.
    # Use first non-zero element.
    mask = (np.abs(v1) > 1e-12)
    if not np.any(mask):
        if np.all(np.abs(v2) < 1e-12):
            return 1.0
        else:
            return None
    idx = np.argmax(mask)
    s = v2[idx] / v1[idx]
    # Check if all match with tolerance
    if np.allclose(v2, s * v1):
        return s
    else:
        return None

matches = []
used_B = set()
for i in range(256):
    for j in range(256):
        if j in used_B:
            continue
        s = find_scaling(A_W1[i], B_W1[j])
        if s is not None and s > 0:
            s_b = find_scaling(np.array([A_b1[i]]), np.array([B_b1[j]]))
            if s_b is not None and np.allclose(s_b, s):
                matches.append((i, j, s))
                used_B.add(j)
                break

print("Number of matches:", len(matches))
# Print some ratios
for i, (ai, bj, s) in enumerate(matches[:10]):
    frac = Fraction(s).limit_denominator(1000000)  # approximate fraction
    print(f"A{ai} -> B{bj}: s={s}, as Fraction: {frac}, is dyadic? {frac.denominator & (frac.denominator - 1) == 0}")
