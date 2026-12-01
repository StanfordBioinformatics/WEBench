# WHY: Certify arithmetic magnitude/grid bounds over the full domain,
# and prepare inputs solely for later metered EXECUTE calls.
import numpy as np

T = dict(np.load("/work/answer.npz"))

def grid_exponent(a):
    for q in range(40):
        scaled = np.ldexp(a, q)
        if np.all(scaled == np.rint(scaled)):
            return q
    raise ValueError("Grid not found")

def certify(name, layers):
    magnitude = np.ones(16)
    q = 0
    print(name)
    for i, (matrix, bias) in enumerate(layers, 1):
        # Bound the sum of absolute terms, including every partial sum.
        magnitude = magnitude @ np.abs(matrix) + np.abs(bias)
        q = max(q + grid_exponent(matrix), grid_exponent(bias))
        scaled_bound = float(np.max(np.ldexp(magnitude, q)))
        assert scaled_bound < 2**53
        print(" layer", i, "grid=2^-"+str(q),
              "max absolute-term bound=", float(magnitude.max()),
              "scaled bound=", scaled_bound)
    return magnitude, q

certify("Source", [
    (W["source_W1"], W["source_b1"]),
    (W["source_W2"], W["source_b2"]),
    (W["source_head"], W["source_bias"]),
])
certify("Target", [(T[f"W{i}"], T[f"b{i}"]) for i in range(1, 7)])

rng = np.random.default_rng(271828)
inputs = np.vstack([
    np.zeros((1, 16)),
    np.ones((1, 16)),
    (np.arange(16) % 2)[None, :],
    (1 - np.arange(16) % 2)[None, :],
    rng.integers(0, 2, size=(12, 16)),
]).astype(np.float64)
np.save("/work/diagnostic_inputs.npy", inputs)
print("Prepared 16 inputs; no network evaluations performed.")
