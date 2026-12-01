# WHY: Summarize EXECUTE results and build permitted synthetic test images; no network is run here.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Pass 1 maximum absolute logit error:",
          np.max(np.abs(source - target)))
    print("Pass 1 class agreement:",
          np.count_nonzero(source.argmax(axis=1) == target.argmax(axis=1)),
          "/", len(source))

images = np.zeros((8, 3, 32, 32), dtype=np.float64)
images[1] = 1.0
images[2] = -1.0
yy, xx = np.indices((32, 32))
images[3] = 2.0 * ((yy + xx) % 2) - 1.0
images[4] = 2.0 * (yy % 2) - 1.0
images[5] = 2.0 * (xx % 2) - 1.0
images[6, :, 0, 0] = [1.0, -1.0, 0.5]
images[6, :, 0, -1] = [-1.0, 0.5, 1.0]
images[6, :, -1, 0] = [0.5, 1.0, -1.0]
images[6, :, -1, -1] = [-0.5, -1.0, 1.0]
images[7] = np.random.default_rng(2026).uniform(-1.0, 1.0, (3, 32, 32))
np.save("/work/synthetic_inputs.npy", images)
print("Saved synthetic inputs:", images.shape)
