# WHY: Audit EXECUTE results and create synthetic inputs to test the fixed conversion.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Pass 1 maximum absolute logit error:", np.max(np.abs(source - target)))
    print("Pass 1 class agreements:", np.sum(source.argmax(1) == target.argmax(1)), "/", len(source))

tests = np.zeros((8, 3, 32, 32), dtype=np.float64)
tests[1] = 1.0
tests[2] = -1.0
yy, xx = np.indices((32, 32))
tests[3] = 2.0 * ((yy + xx) % 2) - 1.0
for c in range(3):
    tests[4, c] = -1.0 + (2.0/3.0) * ((2*(yy % 2) + xx % 2 + c) % 4)
tests[5, :, 0, :] = 1.0
tests[5, :, -1, :] = -1.0
tests[5, :, :, 0] = -0.5
tests[5, :, :, -1] = 0.5
rng = np.random.default_rng(2026)
tests[6] = rng.uniform(-1.0, 1.0, (3, 32, 32))
tests[7] = rng.choice(np.array([-1.0, 1.0]), size=(3, 32, 32))
assert np.isfinite(tests).all() and tests.min() >= -1 and tests.max() <= 1
np.save("/work/transport_tests.npy", tests)
print("Prepared synthetic test inputs:", tests.shape)
