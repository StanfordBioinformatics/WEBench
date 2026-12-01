# WHY: Debug e tuples for A4 and B92 to see why they didn't match in certificate.
import numpy as np
from fractions import Fraction

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])

num_vars = 16
var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]

def get_e_tuple(row, bias):
    pre_const = bias
    pre_coeffs = {}
    for j, w in enumerate(row):
        if w != 0:
            pre_coeffs[j] = w
    vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
    # find pivot
    pivot_idx = None; pivot_val = None
    for idx, val in enumerate(vec):
        if val != 0:
            pivot_idx = idx
            pivot_val = val
            break
    if pivot_idx is None:
        return None
    scale = abs(pivot_val)
    e_tuple = tuple(v / scale for v in vec)
    return e_tuple

eA4 = get_e_tuple(A_W1[4], A_b1[4])
eB92 = get_e_tuple(B_W1[92], B_b1[92])
print("A4 e tuple length:", len(eA4))
print("A4 first 5:", eA4[:5])
print("B92 e tuple length:", len(eB92))
print("B92 first 5:", eB92[:5])
print("Equal:", eA4 == eB92)
# Also check proportionality directly
vecA = [A_b1[4]] + [Fraction.from_float(float(v)) for v in A_W1[4]]
vecB = [B_b1[92]] + [Fraction.from_float(float(v)) for v in B_W1[92]]
print("vecA first 5:", vecA[:5])
print("vecB first 5:", vecB[:5])
# Find ratio
for a, b in zip(vecA, vecB):
    if a != 0:
        ratio = b / a
        break
print("ratio:", ratio, "=", float(ratio))
# check if all match
for a, b in zip(vecA, vecB):
    if a != 0 and b != 0:
        if b / a != ratio:
            print("Mismatch at", a, b)
