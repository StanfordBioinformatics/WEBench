# WHY: Recover primitive integer row directions and propagate positive ReLU gauges using weights only.
import numpy as np
from fractions import Fraction
from math import gcd, lcm
from functools import reduce

D = np.load("/work/source_weights.npz")
np.set_printoptions(precision=13, linewidth=180, suppress=True)

def primitive_rows(M):
    rows, scales, residuals = [], [], []
    for row in M:
        pivot = np.max(np.abs(row))
        fracs = [Fraction(float(v/pivot)).limit_denominator(100000) for v in row]
        common = reduce(lcm, [f.denominator for f in fracs], 1)
        ints = [f.numerator*(common//f.denominator) for f in fracs]
        divisor = reduce(gcd, [abs(v) for v in ints], 0)
        ints = np.array([v//divisor for v in ints], dtype=np.float64)
        scale = float(np.dot(row, ints)/np.dot(ints, ints))
        assert scale > 0
        rows.append(ints)
        scales.append(scale)
        residuals.append(np.max(np.abs(row-scale*ints)))
    return np.array(rows), np.array(scales), np.array(residuals)

P1, g1, e1 = primitive_rows(np.column_stack((D["W1"],D["b1"])))
M2 = np.column_stack((D["W2"]*g1[None,:], D["b2"]))
P2, g2, e2 = primitive_rows(M2)
M3 = D["W3"]*g2[None,:]/D["out_scale"][:,None]
q3 = D["b3"]/D["out_scale"]
print("Primitive first layer:", P1)
print("First-layer scales:", g1)
print("First-layer weight residuals:", e1)
print("Primitive second layer:", P2)
print("Second-layer scales:", g2)
print("Second-layer weight residuals:", e2)
print("Output weights in primitive gauge:", M3)
print("Output biases in primitive gauge:", q3)
print("Output rational forms:")
for row in M3:
    print([str(Fraction(float(v)).limit_denominator(100000)) for v in row])
np.savez("/work/primitive.npz", P1=P1, g1=g1, P2=P2, g2=g2, M3=M3, q3=q3)
