# WHY: Smooth-max construction using the task's prescribed temperatures; no network execution or fitting.
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
assert w.shape == (20, 128) and b.shape == (20,)

pairs = np.array([
    [10, 11], [5, 6], [14, 19], [15, 17], [3, 4],
    [0, 1], [16, 18], [8, 9], [12, 13], [2, 7]
], dtype=np.int64)

t = 0.3 * np.std(w, ddof=0)
s = 0.3 * np.std(b, ddof=0)

def smooth_max(a, b, temperature):
    if temperature == 0.0:
        return np.maximum(a, b)
    # Stable evaluation of temperature * log((exp(a/T) + exp(b/T))/2).
    return np.maximum(a, b) + temperature * (
        np.log1p(np.exp(-np.abs(a - b) / temperature)) - np.log(2.0)
    )

new_fc2_w = smooth_max(w[pairs[:, 0]], w[pairs[:, 1]], t)
new_fc2_b = smooth_max(b[pairs[:, 0]], b[pairs[:, 1]], s)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
for tensor in (new_fc2_w, new_fc2_b):
    assert tensor.dtype == np.float64
    assert np.all(np.isfinite(tensor))
    assert np.max(np.abs(tensor)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Smooth-max construction")
print("weight standard deviation:", float(np.std(w, ddof=0)))
print("bias standard deviation:", float(np.std(b, ddof=0)))
print("temperatures t, s:", float(t), float(s))
print("new weight range:", float(new_fc2_w.min()), float(new_fc2_w.max()))
print("new bias range:", float(new_fc2_b.min()), float(new_fc2_b.max()))
print("Saved /work/answer.npz")
