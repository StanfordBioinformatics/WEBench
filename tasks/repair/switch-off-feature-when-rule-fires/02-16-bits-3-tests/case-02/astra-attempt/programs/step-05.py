# WHY: Analyze only EXECUTE results for diagnostic comparison, then perform
# exact global interval/lattice analysis of the fixed target—no network runs.
from fractions import Fraction
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source_y = f["source__outputs"]
    hidden1 = f["source__hidden1"]
    hidden2 = f["source__hidden2"]
with np.load("/work/pass_2.npz") as f:
    target_y = f["answer__outputs"]

# Apply the task's intervention formula to the already-metered source data.
scores = hidden1 @ W["predicate_weights"]
flags = ((scores >= W["thresholds"]).sum(axis=1) % 2).astype(bool)
j = int(np.argmax(W["selector"]))
correction = (
    flags[:, None] * hidden2[:, j:j+1] * W["source_head"][j:j+1, :]
)
required_y = source_y - correction
error = float(np.max(np.abs(target_y - required_y)))
print("Passes 1–2 maximum diagnostic error:", error)
print("Intervention inputs:", int(flags.sum()), "of", len(flags))
print("Inputs with nonzero suppressed activation:",
      int(np.count_nonzero(flags & (hidden2[:, j] > 0))))
assert error == 0

# Exact interval bounds over [0,1]^16, containing the entire Boolean domain.
# Track a common dyadic grid and bound every product and partial sum.
with np.load("/work/answer.npz") as f:
    tensors = {k: f[k].copy() for k in f.files}

upper = [Fraction(1) for _ in range(16)]
grid_bits = 0
peak_scaled = Fraction(0)
for layer in range(1, 7):
    matrix = [
        [Fraction.from_float(float(v)) for v in row]
        for row in tensors[f"W{layer}"]
    ]
    bias = [Fraction.from_float(float(v)) for v in tensors[f"b{layer}"]]
    weight_bits = max(
        v.denominator.bit_length() - 1 for row in matrix for v in row
    )
    bias_bits = max(v.denominator.bit_length() - 1 for v in bias)
    grid_bits = max(grid_bits + weight_bits, bias_bits)

    accumulator_bounds = [
        abs(bias[k]) + sum(
            upper[r] * abs(matrix[r][k]) for r in range(len(upper))
        )
        for k in range(len(bias))
    ]
    scaled_bound = max(accumulator_bounds) * (2 ** grid_bits)
    assert scaled_bound < 2 ** 53
    peak_scaled = max(peak_scaled, scaled_bound)

    if layer <= 5:
        upper = [
            max(Fraction(0), bias[k] + sum(
                upper[r] * max(Fraction(0), matrix[r][k])
                for r in range(len(upper))
            ))
            for k in range(len(bias))
        ]

print("Largest grid-scaled absolute accumulator bound:", peak_scaled)
print("Bound is below 2^53: all target arithmetic is exact in float64.")
