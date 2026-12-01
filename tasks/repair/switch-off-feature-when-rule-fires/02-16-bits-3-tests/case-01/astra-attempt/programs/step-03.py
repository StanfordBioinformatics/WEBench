# WHY: Certify exact dyadic arithmetic using whole-domain magnitude bounds.
# These are interval bounds, not network evaluations at particular inputs.
import numpy as np

T = dict(np.load("/work/answer.npz"))
source_layers = [
    (np.asarray(W["source_W1"]), np.asarray(W["source_b1"])),
    (np.asarray(W["source_W2"]), np.asarray(W["source_b2"])),
    (np.asarray(W["source_head"]), np.asarray(W["source_bias"])),
]
target_layers = [(T[f"W{i}"], T[f"b{i}"]) for i in range(1, 7)]

for name, layers in [("source", source_layers), ("target", target_layers)]:
    magnitude_bound = np.ones(16, dtype=np.float64)  # Entire Boolean input box.
    for depth, (weights, bias) in enumerate(layers, 1):
        # Every parameter is a multiple of 1/4.
        assert np.array_equal(weights * 4, np.rint(weights * 4))
        assert np.array_equal(bias * 4, np.rint(bias * 4))
        # Bound every product, partial sum, and resulting activation in magnitude.
        magnitude_bound = magnitude_bound @ np.abs(weights) + np.abs(bias)
        numerator_bound = float(np.max(magnitude_bound)) * (4 ** depth)
        # At depth d, all arithmetic lies on the lattice 4**(-d).
        assert numerator_bound < 2**53
        print(name, "layer", depth,
              "absolute-term bound", float(np.max(magnitude_bound)),
              "lattice numerator bound", numerator_bound)

assert np.array_equal(T["W1"], W["source_W1"])
assert np.array_equal(T["b1"], W["source_b1"])
assert np.array_equal(T["W2"][:, :8], W["source_W2"])
assert np.array_equal(T["b2"][:8], W["source_b2"])
assert np.array_equal(T["W6"], W["source_head"])
assert np.array_equal(T["b6"], W["source_bias"])
print("Exact-arithmetic and source-copy certificates passed.")
