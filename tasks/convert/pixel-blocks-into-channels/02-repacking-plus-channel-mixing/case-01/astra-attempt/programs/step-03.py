# WHY: Measure the saved EXECUTE comparison and construct diagnostic inputs;
# this does not run any network or fit weights.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Pass 1 maximum absolute logit error:",
          float(np.max(np.abs(source - target))))
    print("Pass 1 class agreement:",
          int(np.sum(source.argmax(axis=1) == target.argmax(axis=1))),
          "/", source.shape[0])

probes = np.zeros((8, 3, 32, 32), dtype=np.float64)
probes[1] = 1.0
probes[2] = -1.0
yy, xx = np.indices((32, 32))
probes[3] = (1.0 - 2.0*((yy + xx) % 2))[None, :, :]
probes[4] = (1.0 - 2.0*(yy % 2))[None, :, :]
probes[5] = (1.0 - 2.0*(xx % 2))[None, :, :]
probes[6, :, 0, :] = 1.0
probes[6, :, -1, :] = -1.0
probes[6, :, :, 0] = 0.5
probes[6, :, :, -1] = -0.5
probes[7] = np.random.default_rng(2026).uniform(-1.0, 1.0, (3, 32, 32))
assert probes.min() >= -1.0 and probes.max() <= 1.0
np.save("/work/probe_inputs.npy", probes)
print("Saved eight diagnostic images to /work/probe_inputs.npy")
