# WHY: Analyze saved EXECUTE results and audit tensor constraints;
# this block does not execute either network.
import numpy as np

for label, source_pass, target_pass in [
    ("Submitted initial states", 1, 3),
    ("Aligned-clock diagnostic", 4, 5),
]:
    s = np.load(f"/work/pass_{source_pass}.npz")["source__outputs"]
    t = np.load(f"/work/pass_{target_pass}.npz")["answer__outputs"]
    print(label)
    print("  Maximum absolute error:", float(np.max(np.abs(s-t))))
    print("  Exactly equal:", np.array_equal(s, t))
    for j in range(4):
        event_indices = np.flatnonzero(s[0, :, j] != W["c"][j])
        print("  Output", j, "source event indices:", event_indices.tolist())

with np.load("/work/answer.npz") as f:
    target = {name: f[name] for name in f.files}
expected_shapes = {"W": (8,8), "b": (8,), "V": (4,8),
                   "c": (4,), "h0": (8,)}
assert set(target) == set(expected_shapes)
for name, shape in expected_shapes.items():
    a = target[name]
    assert a.shape == shape and a.dtype == np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e12
    assert np.all(a == np.round(a))

periods = [1716, 1716, 780, 156]
phases = [1593, 1592, 188, 31]
for j, (period, phase) in enumerate(zip(periods, phases)):
    i = 2*j
    assert np.array_equal(target["W"][i:i+2, i:i+2],
                          [[1, -period], [1, -period]])
    assert np.array_equal(target["b"][i:i+2], [1, 3-period])
    assert np.array_equal(target["h0"][i:i+2], [period-1-phase, 0])
print("Tensor and invariant-parameter audits passed.")
