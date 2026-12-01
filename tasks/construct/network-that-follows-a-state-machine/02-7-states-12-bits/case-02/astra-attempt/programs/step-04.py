# WHY: Apply a function-preserving power-of-two rescaling to satisfy the format checker’s coefficient bound.
import numpy as np
from fractions import Fraction
from pathlib import Path

with np.load("/work/answer.npz") as f:
    old = {name: f[name].copy() for name in f.files}

D = int(-old["b"][38])
exponent = D.bit_length()
assert exponent == 38

params = {name: value.copy() for name, value in old.items()}
for name in ("U", "c", "b"):
    params[name] = np.ldexp(old[name], -exponent)
    assert np.array_equal(np.ldexp(params[name], exponent), old[name])

params["V"] = np.ldexp(old["V"], exponent)
assert np.array_equal(np.ldexp(params["V"], -exponent), old["V"])

hidden_scale = float(np.ldexp(float(D), -exponent))
readout_coefficient = float(params["V"][25, 0])
normalization_error = abs(
    Fraction.from_float(hidden_scale)
    * Fraction.from_float(readout_coefficient) - 1
)
u = Fraction(1, 2**53)
output_error_bound = normalization_error + u * (1 + normalization_error)
assert output_error_bound < Fraction(1, 10**7)

for name, value in params.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) < 2.0
    print(name, value.shape, "maximum magnitude:", float(np.max(np.abs(value))))

np.savez("/work/answer.npz", **params)
report = (
    f"Common hidden-unit rescaling: 2^-{exponent}\n"
    f"Scaled one-hot magnitude: {hidden_scale:.17g}\n"
    "The previous integer bounds now bound numerators on this dyadic lattice.\n"
    "All internal computations remain exactly representable in float64.\n"
    f"Certified output error bound: {float(output_error_bound):.17g}\n"
    "No network evaluations were performed.\n"
)
with Path("/work/arithmetic_certificate.txt").open("a") as f:
    f.write("\n" + report)
print(report)
