# WHY: Measure saved EXECUTE outputs and construct test inputs; no network is run here.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Pass 1 maximum absolute logit error:", np.max(np.abs(source - target)))
    print("Pass 1 class agreement:",
          np.count_nonzero(source.argmax(axis=1) == target.argmax(axis=1)),
          "/", len(source))

probes = np.zeros((8, 3, 32, 32), dtype=np.float64)
probes[1] = 1.0
probes[2] = -1.0
yy, xx = np.indices((32, 32))
probes[3] = 2.0 * ((yy + xx) % 2) - 1.0
probes[4, :, 0, :] = 1.0
probes[4, :, -1, :] = -1.0
probes[4, :, :, 0] = 1.0
probes[4, :, :, -1] = -1.0
probes[5, :, 0, 0] = [1.0, -1.0, 0.5]
probes[5, :, 0, -1] = [-0.5, 1.0, -1.0]
probes[5, :, -1, 0] = [-1.0, 0.5, 1.0]
probes[5, :, -1, -1] = [0.5, -1.0, 1.0]
rng = np.random.default_rng(923)
probes[6] = rng.uniform(-1.0, 1.0, size=(3, 32, 32))
probes[7] = rng.choice([-1.0, 1.0], size=(3, 32, 32))
assert probes.min() >= -1.0 and probes.max() <= 1.0
np.save("/work/probes.npy", probes)
print("Saved eight probes to /work/probes.npy")
