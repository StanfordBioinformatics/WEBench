# WHY: Inspect the rejected file and apply an algebraically equivalent dyadic hidden-state rescaling, without evaluating a network.
import numpy as np

path = "/work/answer.npz"
with np.load(path) as f:
    p = {name: f[name].copy() for name in f.files}

print("Before dyadic rescaling:")
for name, a in p.items():
    print(name, a.shape, a.dtype, "max_abs =", float(np.max(np.abs(a))))
    assert a.dtype == np.float64 and np.all(np.isfinite(a))

# Positive homogeneity: h_new = 2^-25 * h_old at every layer.
for name in ("U", "c", "b"):
    old = p[name].copy()
    p[name] = np.ldexp(old, -25)
    assert np.array_equal(np.ldexp(p[name], 25), old)
old_V = p["V"].copy()
p["V"] = np.ldexp(old_V, 25)
assert np.array_equal(np.ldexp(p["V"], -25), old_V)

assert max(float(np.max(np.abs(a))) for a in p.values()) < 2.0
np.savez(path, **p)

print("After dyadic rescaling:")
for name, a in p.items():
    print(name, a.shape, a.dtype, "max_abs =", float(np.max(np.abs(a))))
print("New active-state scale:", np.ldexp(41198772.0, -25))
print("Exact dyadic lattice retained; readout error bound remains 3 * 2^-53.")
print("Saved /work/answer.npz; no network evaluations performed.")
