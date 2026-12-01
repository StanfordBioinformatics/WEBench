# WHY: Implement the certificate construction algorithm. Start with layer 1.
import numpy as np
from fractions import Fraction
import sys

# Load weights from W (already available as dict)
# We'll define helper functions and classes.

class AffExpr:
    __slots__ = ('const', 'coeffs')
    def __init__(self, const=Fraction(0), coeffs=None):
        self.const = Fraction(const) if not isinstance(const, Fraction) else const
        self.coeffs = {}
        if coeffs:
            for v, c in coeffs.items():
                fc = Fraction(c) if not isinstance(c, Fraction) else c
                if fc != 0:
                    self.coeffs[v] = fc
    def copy(self):
        return AffExpr(self.const, dict(self.coeffs))
    def __add__(self, other):
        if isinstance(other, (int, Fraction)):
            return AffExpr(self.const + other, dict(self.coeffs))
        elif isinstance(other, AffExpr):
            new_coeffs = dict(self.coeffs)
            for v, c in other.coeffs.items():
                if v in new_coeffs:
                    new_coeffs[v] += c
                    if new_coeffs[v] == 0:
                        del new_coeffs[v]
                else:
                    new_coeffs[v] = c
            return AffExpr(self.const + other.const, new_coeffs)
        else:
            return NotImplemented
    def __radd__(self, other):
        return self + other
    def __sub__(self, other):
        return self + (-other)
    def __neg__(self):
        return self * Fraction(-1)
    def __mul__(self, scalar):
        if isinstance(scalar, (int, Fraction)):
            if scalar == 0:
                return AffExpr()
            new_coeffs = {}
            for v, c in self.coeffs.items():
                new_coeffs[v] = c * scalar
            return AffExpr(self.const * scalar, new_coeffs)
        else:
            return NotImplemented
    def __rmul__(self, scalar):
        return self * scalar
    def __truediv__(self, scalar):
        if isinstance(scalar, (int, Fraction)):
            return self * (Fraction(1) / scalar)
        else:
            return NotImplemented
    def is_zero(self):
        return self.const == 0 and len(self.coeffs) == 0
    def __eq__(self, other):
        if not isinstance(other, AffExpr):
            return False
        return self.const == other.const and self.coeffs == other.coeffs
    def __hash__(self):
        return hash((self.const, tuple(sorted(self.coeffs.items()))))
    def __repr__(self):
        terms = [f"{self.const}"]
        for v, c in sorted(self.coeffs.items()):
            terms.append(f"{c}*{v}")
        return " + ".join(terms)

def frac_val(x):
    # Convert numpy float or int to Fraction exactly
    return Fraction(x)

# Variable names for x
x_vars = [f'x_{i}' for i in range(16)]

# Bounds for x
x_bounds = {v: (Fraction(-1), Fraction(1)) for v in x_vars}

# Helper to compute bounds of an expression given variable bounds
def compute_bounds(expr, var_bounds):
    mn = expr.const
    mx = expr.const
    for v, c in expr.coeffs.items():
        vmin, vmax = var_bounds[v]
        if c > 0:
            mn += c * vmin
            mx += c * vmax
        else:
            mn += c * vmax
            mx += c * vmin
    return mn, mx

# Layer 1: create units for A and B
A_W1 = W['A_W1']
A_b1 = W['A_b1']
B_W1 = W['B_W1']
B_b1 = W['B_b1']

def make_unit_l1(network, idx, W1, b1):
    expr = AffExpr(frac_val(b1[idx]))
    for j in range(16):
        w = frac_val(W1[idx, j])
        if w != 0:
            expr.coeffs[f'x_{j}'] = w
    # compute bounds
    mn, mx = compute_bounds(expr, x_bounds)
    return {
        'network': network,
        'index': idx,
        'expr': expr,
        'min': mn,
        'max': mx,
        'kind': None,
        'group': None,
        'scale': None,
    }

A_units1 = [make_unit_l1('A', i, A_W1, A_b1) for i in range(256)]
B_units1 = [make_unit_l1('B', i, B_W1, B_b1) for i in range(256)]

# Combine in order: A then B
all_units1 = A_units1 + B_units1

# Classify kind
for u in all_units1:
    if u['max'] <= 0:
        u['kind'] = 0
    elif u['min'] >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

print("Layer 1 kind counts A:",
      sum(1 for u in A_units1 if u['kind']==0),
      sum(1 for u in A_units1 if u['kind']==1),
      sum(1 for u in A_units1 if u['kind']==2))
print("Layer 1 kind counts B:",
      sum(1 for u in B_units1 if u['kind']==0),
      sum(1 for u in B_units1 if u['kind']==1),
      sum(1 for u in B_units1 if u['kind']==2))
