# WHY: Check A_W4 weights for specific units to verify output coefficients.
import numpy as np
from fractions import Fraction

A_W4 = W['A_W4']
print("A_W4 shape:", A_W4.shape)
print("A_W4[0,1]:", A_W4[0,1])
print("A_W4[0,1] as Fraction:", Fraction.from_float(A_W4[0,1]))
# Also check the first few weights
print("A_W4[0,:10]:", A_W4[0,:10])
B_W4 = W['B_W4']
print("B_W4[0,:10]:", B_W4[0,:10])
