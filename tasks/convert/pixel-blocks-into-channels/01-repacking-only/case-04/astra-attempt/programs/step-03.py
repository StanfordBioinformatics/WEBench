# WHY: Compare already-returned EXECUTE outputs and construct boundary probes; no network is run here.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Pass 1 maximum absolute logit error:", np.max(np.abs(source - target)))
    print("Pass 1 class agreement:", np.mean(source.argmax(axis=1) == target.argmax(axis=1)))

inputs = np.zeros((8, 3, 32, 32), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
inputs[3, :, 0, 0] = [1.0, -1.0, 0.5]
inputs[4, :, -1, -1] = [-1.0, 0.5, 1.0]

channel_values = np.array([1.0, -1.0, 0.5])
inputs[5, :, 0, :] = channel_values[:, None]
inputs[5, :, -1, :] = channel_values[:, None]
inputs[5, :, :, 0] = channel_values[:, None]
inputs[5, :, :, -1] = channel_values[:, None]

row, col = np.indices((32, 32))
checkerboard = 2.0 * ((row + col) % 2) - 1.0
inputs[6] = channel_values[:, None, None] * checkerboard
inputs[7] = np.random.default_rng(2026).uniform(-1.0, 1.0, size=(3, 32, 32))

assert inputs.min() >= -1.0 and inputs.max() <= 1.0
np.save("/work/boundary_inputs.npy", inputs)
print("Saved eight probes to /work/boundary_inputs.npy")
