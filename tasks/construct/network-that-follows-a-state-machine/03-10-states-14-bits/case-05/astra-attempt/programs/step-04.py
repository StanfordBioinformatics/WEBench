# WHY: Prepare EXECUTE inputs and direct program-reference answers for a
# diagnostic comparison, without running a neural network or changing weights.
import numpy as np
inputs = np.empty((16, 14), dtype=np.float64)
inputs[0] = 0
inputs[1] = 1
inputs[2] = np.arange(14) % 2
inputs[3] = 1 - inputs[2]
inputs[4:] = np.random.default_rng(4014).integers(0, 2, size=(12, 14))

table = np.stack([
    np.argmax(W["transition_zero"], axis=1),
    np.argmax(W["transition_one"], axis=1)
])
expected = []
for word in inputs:
    state = int(np.argmax(W["initial"]))
    for bit in word:
        state = int(table[int(bit), state])
    expected.append(float(W["accept"][state]))

np.save("/work/probe_inputs.npy", inputs)
np.save("/work/probe_expected.npy", np.asarray(expected).reshape(-1, 1))
print("Reference answers:", expected)
print("Prepared 16 diagnostic inputs; submission unchanged.")
