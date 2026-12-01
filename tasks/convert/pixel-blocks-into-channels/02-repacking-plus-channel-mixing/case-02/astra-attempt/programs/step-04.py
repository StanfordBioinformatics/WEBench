# WHY: Measure saved EXECUTE results and construct diagnostic inputs.
# This block does not run either network or fit any weights.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    source = data["source__outputs"]
    target = data["answer__outputs"]
    print("Pass 1 maximum absolute logit error:",
          float(np.max(np.abs(source - target))))
    print("Pass 1 class agreements:",
          int(np.sum(source.argmax(axis=1) == target.argmax(axis=1))),
          "/", len(source))

inputs = np.zeros((8, 3, 32, 32), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
yy, xx = np.indices((32, 32))
inputs[3] = 2.0 * ((yy + xx) % 2) - 1.0
for c in range(3):
    inputs[4, c, 0, 0] = 1.0
    inputs[4, c, 0, -1] = -1.0
    inputs[4, c, -1, 0] = -1.0
    inputs[4, c, -1, -1] = 1.0
inputs[5] = -1.0
inputs[5, :, 0, :] = 1.0
inputs[5, :, -1, :] = 1.0
inputs[5, :, :, 0] = 1.0
inputs[5, :, :, -1] = 1.0
inputs[6, 0] = 2.0 * (yy % 2) - 1.0
inputs[6, 1] = 2.0 * (xx % 2) - 1.0
inputs[6, 2] = 2.0 * ((yy + xx) % 2) - 1.0
inputs[7] = np.random.default_rng(2026).uniform(-1.0, 1.0, (3, 32, 32))
np.save("/work/diagnostic_inputs.npy", inputs)
print("Saved eight diagnostic inputs.")
