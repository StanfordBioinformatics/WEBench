# WHY: Construct numeric test inputs; this does not evaluate a network or fit weights.
import numpy as np

x = np.zeros((8, 64, 8), dtype=np.float64)
x[1] = 1.0
x[2] = -1.0
x[3] = np.where(np.arange(64)[:, None] % 2 == 0, 1.0, -1.0)
x[4, 0] = np.linspace(-1.0, 1.0, 8)
x[5, 63] = np.linspace(1.0, -1.0, 8)
rng = np.random.default_rng(2026)
x[6] = rng.uniform(-1.0, 1.0, (64, 8))
x[7] = rng.choice(np.array([-1.0, 1.0]), size=(64, 8))
assert np.max(np.abs(x)) <= 1.0
np.save("/work/transport_inputs.npy", x)
print("Saved eight bounded 64x8 numeric inputs.")
