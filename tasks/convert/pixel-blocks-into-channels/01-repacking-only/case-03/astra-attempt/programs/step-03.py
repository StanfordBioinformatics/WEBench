# WHY: Analyze EXECUTE results and construct test inputs without running any network.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Pass 1 maximum absolute logit error:", np.max(np.abs(source - target)))
    print("Pass 1 class agreement:", np.mean(source.argmax(axis=1) == target.argmax(axis=1)))

inputs = np.zeros((8, 3, 32, 32), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
yy, xx = np.indices((32, 32))
inputs[3] = 2.0 * ((yy + xx) % 2) - 1.0
inputs[4] = 2.0 * (yy % 2) - 1.0
inputs[5] = 2.0 * (xx % 2) - 1.0
inputs[6, :, 0, :] = 1.0
inputs[6, :, -1, :] = -1.0
inputs[6, :, :, 0] = -1.0
inputs[6, :, :, -1] = 1.0
inputs[7] = np.random.default_rng(2026).uniform(-1.0, 1.0, (3, 32, 32))
assert inputs.min() >= -1.0 and inputs.max() <= 1.0
np.save("/work/transport_test_inputs.npy", inputs)
print("Saved eight synthetic test images:", inputs.shape)
