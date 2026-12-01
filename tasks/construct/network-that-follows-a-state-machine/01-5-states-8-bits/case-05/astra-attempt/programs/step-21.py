# WHY: Verification only—compare saved EXECUTE results against the finite-state
# specification using discrete table lookups, without evaluating or modifying the network.
import numpy as np

p = np.load("/work/program.npz")
inputs = np.load("/work/all_inputs.npy").astype(np.int64)
table = np.stack([
    np.argmax(p["transition_zero"], axis=1),
    np.argmax(p["transition_one"], axis=1),
])
state = np.full(256, int(np.argmax(p["initial"])), dtype=np.int64)
for coordinate in range(8):
    state = table[inputs[:, coordinate], state]
expected = p["accept"][state, None]

observed = np.concatenate([
    np.load(f"/work/pass_{k}.npz")["answer__outputs"]
    for k in range(1, 17)
], axis=0)
assert observed.shape == (256, 1)
assert np.isfinite(observed).all()
errors = np.abs(observed - expected)
print("Verified inputs:", len(inputs))
print("Maximum absolute error:", float(errors.max()))
print("Inputs exceeding 1e-7:", int(np.count_nonzero(errors > 1e-7)))
assert np.all(errors <= 1e-7)
