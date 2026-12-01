# WHY: Build exact rational representation of weights and attempt to construct certificate.
import numpy as np
from fractions import Fraction
import math

# Load all weights
A_W1 = W['A_W1']
A_b1 = W['A_b1']
A_W2 = W['A_W2']
A_b2 = W['A_b2']
A_W3 = W['A_W3']
A_b3 = W['A_b3']
A_W4 = W['A_W4']
A_b4 = W['A_b4']

B_W1 = W['B_W1']
B_b1 = W['B_b1']
B_W2 = W['B_W2']
B_b2 = W['B_b2']
B_W3 = W['B_W3']
B_b3 = W['B_b3']
B_W4 = W['B_W4']
B_b4 = W['B_b4']

# Convert a float64 array to array of Fraction exactly
def to_frac_array(arr):
    # arr is numpy array of float64
    # Fraction(float) gives exact rational representation.
    vec = np.vectorize(lambda x: Fraction(x))
    return vec(arr)

# We'll do it on the fly rather than converting all at once due to memory.

def frac(x):
    return Fraction(x)

# Define variable names
def x_var(i):
    return f'x_{i+1}'  # 1-indexed for readability

def g_var(l, k):
    return f'g_{l}_{k}'

# We'll represent an affine expression as: constant (Fraction), and dict mapping variable -> Fraction coeff.

class AffExpr:
    __slots__ = ('const', 'coeffs')
    def __init__(self, const=Fraction(0), coeffs=None):
        self.const = Fraction(const)
        self.coeffs = coeffs if coeffs is not None else {}
    def __add__(self, other):
        if isinstance(other, (int, Fraction)):
            return AffExpr(self.const + other, dict(self.coeffs))
        elif isinstance(other, AffExpr):
            new_coeffs = dict(self.coeffs)
            for v, c in other.coeffs.items():
                new_coeffs[v] = new_coeffs.get(v, Fraction(0)) + c
            return AffExpr(self.const + other.const, new_coeffs)
        else:
            return NotImplemented
    def __radd__(self, other):
        return self + other
    def __mul__(self, scalar):
        if isinstance(scalar, (int, Fraction)):
            new_coeffs = {v: c * scalar for v, c in self.coeffs.items()}
            return AffExpr(self.const * scalar, new_coeffs)
        else:
            return NotImplemented
    def __rmul__(self, scalar):
        return self * scalar
    def __sub__(self, other):
        return self + (other * -1)
    def __neg__(self):
        return self * -1
    def copy(self):
        return AffExpr(self.const, dict(self.coeffs))
    def __repr__(self):
        return f"AffExpr({self.const}, {self.coeffs})"

# Bounds for variables
class VarBounds:
    def __init__(self):
        self.bounds = {}  # var -> (min, max)
    def set(self, var, min_val, max_val):
        self.bounds[var] = (Fraction(min_val), Fraction(max_val))
    def get(self, var):
        return self.bounds[var]

# Compute min and max of an AffExpr given VarBounds
def expr_bounds(expr, varbounds):
    min_val = expr.const
    max_val = expr.const
    for v, c in expr.coeffs.items():
        vmin, vmax = varbounds.get(v)
        if c > 0:
            min_val += c * vmin
            max_val += c * vmax
        else:
            min_val += c * vmax
            max_val += c * vmin
    return min_val, max_val

# For layer 1, variables are only x_i with bounds [-1, 1]
vbounds1 = VarBounds()
for i in range(16):
    vbounds1.set(x_var(i), -1, 1)

# Process layer 1 for one network
def process_layer1(W1, b1, vbounds, network_name):
    # W1: (256, 16), b1: (256,)
    # Returns list of unit infos for layer 1
    units = []
    for i in range(256):
        expr = AffExpr()
        for j in range(16):
            coeff = frac(W1[i, j])
            if coeff != 0:
                expr.coeffs[x_var(j)] = coeff
        expr.const = frac(b1[i])
        min_val, max_val = expr_bounds(expr, vbounds)
        # Determine kind
        if max_val <= 0:
            kind = 0
        elif min_val >= 0:
            kind = 1
        else:
            kind = 2
        units.append({
            'index': i,
            'expr': expr,
            'min': min_val,
            'max': max_val,
            'kind': kind,
            'group': None,
            'scale': None,
            'network': network_name
        })
    return units

A_units1 = process_layer1(A_W1, A_b1, vbounds1, 'A')
B_units1 = process_layer1(B_W1, B_b1, vbounds1, 'B')

# Count kinds
for name, units in [('A', A_units1), ('B', B_units1)]:
    kinds = [u['kind'] for u in units]
    print(f"{name} layer 1: kind 0: {kinds.count(0)}, kind 1: {kinds.count(1)}, kind 2: {kinds.count(2)}")
