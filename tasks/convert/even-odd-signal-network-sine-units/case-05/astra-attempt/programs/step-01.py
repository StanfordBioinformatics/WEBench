# WHY: Construct the exact two-phase transport and audit its coefficients,
# without evaluating any network on an input.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
src = {name: np.asarray(W[name], dtype=np.float64)
       for name in ("K1", "b1", "K2", "b2", "head", "offset", "g2")}

def pack_kernel(K, target_taps):
    L, cin, cout = K.shape
    packed = np.zeros((target_taps, 2 * cin, 2 * cout), dtype=np.float64)
    for p in range(2):
        for lag in range(L):
            r = (p - lag) % 2
            d = (lag - p + r) // 2
            assert 0 <= d < target_taps
            packed[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout] = K[lag]
    return packed

target = {
    "K1": pack_kernel(src["K1"], 9),
    "b1": np.tile(src["b1"], 2),
    "K2": pack_kernel(src["K2"], 5),
    "b2": np.tile(src["b2"], 2),
    "head": np.concatenate((src["head"] / 2, src["head"] / 2), axis=0),
    "offset": src["offset"].copy(),
    "g2": np.tile(src["g2"], 2),
}

# Independently audit every target kernel block using the inverse lag formula.
max_coefficient_error = 0.0
for name in ("K1", "K2"):
    K, P = src[name], target[name]
    L, cin, cout = K.shape
    for d in range(P.shape[0]):
        for r in range(2):
            for p in range(2):
                lag = 2*d + p - r
                block = P[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout]
                if 0 <= lag < L:
                    error = float(np.max(np.abs(block - K[lag])))
                    max_coefficient_error = max(max_coefficient_error, error)
                    assert np.array_equal(block, K[lag])
                else:
                    assert np.count_nonzero(block) == 0

for name in ("b1", "b2", "g2"):
    width = src[name].size
    for p in range(2):
        assert np.array_equal(target[name][p*width:(p+1)*width], src[name])

width = src["head"].shape[0]
for p in range(2):
    assert np.array_equal(2 * target["head"][p*width:(p+1)*width], src["head"])
assert np.array_equal(target["offset"], src["offset"])

expected_shapes = {
    "K1": (9, 16, 256), "b1": (256,),
    "K2": (5, 256, 128), "b2": (128,),
    "head": (128, 1), "offset": (1,), "g2": (128,),
}
for name, shape in expected_shapes.items():
    assert target[name].shape == shape
    assert target[name].dtype == np.float64
    assert np.isfinite(target[name]).all()

parameter_count = sum(a.size for a in target.values())
assert parameter_count == 201345
np.savez("/work/answer.npz", **target)

print("Saved /work/answer.npz")
print("Maximum kernel coefficient audit error:", max_coefficient_error)
print("Bias, gate, head scaling, offset, and zero-block audits passed.")
print("Float64 parameter count:", parameter_count)
