# WHY: Compare EXECUTE results with the specification, and prepare analytic boundary-case inputs.
# This code evaluates only the reference program, never the recurrent network.
import numpy as np

def reference(steps, phases=(5, 2, 7), counts=(5, 6, 4)):
    n4, n5, n6 = counts
    a = g4 = bb = g5 = g6 = d = e = 0
    y = np.empty((steps + 1, 4), dtype=np.float64)
    for t in range(steps + 1):
        y[t] = (1 + 2*e, g6, 2 + 5*g5, 2 + 4*d)
        x1 = (phases[0] + t) % 11
        x2 = (phases[1] + t) % 6
        x3 = (phases[2] + t) % 10
        n4 += a
        n5 += bb
        n6 += g5
        next_a = int(x1 == 10 and x2 == 5)
        next_g4 = int(a == 1 and n4 % 7 == 0)
        next_b = int(g4 == 1 and x3 == 0)
        next_g5 = int(bb == 1 and n5 % 8 == 0)
        next_g6 = int(g5 == 1 and n6 % 7 == 0)
        next_d = int(x1 == 0 and x2 == 0)
        next_e = int(g4 == 1 and x3 == 9)
        a, g4, bb, g5, g6, d, e = (
            next_a, next_g4, next_b, next_g5, next_g6, next_d, next_e
        )
    return y

with np.load("/work/pass_1.npz") as result:
    observed = result["answer__outputs"][0]
expected = reference(observed.shape[0] - 1)
error = np.abs(observed - expected)
print("Pass 1 rows checked:", len(expected))
print("Pass 1 maximum absolute error:", error.max())
print("Pass 1 per-output maximum errors:", error.max(axis=0))
assert np.array_equal(observed, expected)

cases = [
    ((10, 5, 8), (6, 7, 6)),
    ((10, 5, 7), (6, 7, 6)),
]
inputs = []
targets = []
for phases, counts in cases:
    h = np.zeros(38, dtype=np.float64)
    for start, modulus, phase in zip((0, 3, 6), (11, 6, 10), phases):
        h[start] = phase
        h[start + 1] = int(phase == modulus - 1)
        h[start + 2] = int(phase == 0)
    h[[10, 13, 15]] = counts
    inputs.append(h)
    targets.append(reference(4096, phases, counts))

np.save("/work/diagnostic_inputs.npy", np.stack(inputs))
np.save("/work/diagnostic_expected.npy", np.stack(targets))
print("Prepared two diagnostic starting states; submitted weights and h0 unchanged.")
