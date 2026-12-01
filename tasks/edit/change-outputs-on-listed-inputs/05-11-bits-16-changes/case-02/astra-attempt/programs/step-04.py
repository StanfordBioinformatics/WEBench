# WHY: Write the exact indicator-based edit and certify arithmetic using only weight grids and global bounds; no network is evaluated.
import numpy as np

s = np.load("/work/supplied.npz")
measured = np.load("/work/pass_1.npz")
print("Measurement keys:", measured.files)
source_values = np.asarray(measured["source__outputs"], dtype=np.float64)
p = s["edit_inputs"]
targets = s["edit_targets"]
delta = targets - source_values
assert source_values.shape == (16, 1)
assert np.array_equal(source_values + delta, targets)

W1 = np.concatenate([s["source_W1"], (2.0*p - 1.0).T], axis=1)
b1 = np.concatenate([s["source_b1"], 1.0 - p.sum(axis=1)])
Wo = np.concatenate([s["source_Wo"], delta], axis=0)
bo = s["source_bo"].copy()
arrays = dict(W1=W1, b1=b1, Wo=Wo, bo=bo)
assert {k: a.shape for k, a in arrays.items()} == {
    "W1": (11, 28), "b1": (28,), "Wo": (28, 1), "bo": (1,)
}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values())
for name in arrays:
    original = s["source_" + name]
    copied = {"W1": W1[:, :12], "b1": b1[:12], "Wo": Wo[:12], "bo": bo}[name]
    assert np.array_equal(original, copied)
np.savez("/work/answer.npz", **arrays)
print("Indicator output weights:", delta.ravel().tolist())

def grid_exponent(a):
    for e in range(41):
        scaled = np.ldexp(a, e)
        if np.all(scaled == np.rint(scaled)):
            return e
    raise ValueError("No small dyadic grid certificate")

def certify(label, w, b, v, c):
    eh = max(grid_exponent(w), grid_exponent(b))
    ev = grid_exponent(v)
    ec = grid_exponent(c)
    wi = [[int(z) for z in row] for row in np.ldexp(w, eh)]
    bi = [int(z) for z in np.ldexp(b, eh)]
    vi = [int(z) for z in np.ldexp(v.ravel(), ev)]
    ci = [int(z) for z in np.ldexp(c.ravel(), ec)]
    # Bounds on every partial sum for every binary input, not point evaluations.
    hidden_bounds = [
        sum(abs(row[j]) for row in wi) + abs(bi[j])
        for j in range(len(bi))
    ]
    ey = max(eh + ev, ec)
    output_bound = (
        sum(h * abs(vj) for h, vj in zip(hidden_bounds, vi)) * 2**(ey-eh-ev)
        + sum(abs(z) for z in ci) * 2**(ey-ec)
    )
    assert max(hidden_bounds) < 2**53
    assert output_bound < 2**53
    print(label, {
        "hidden_grid_exponent": eh,
        "output_grid_exponent": ey,
        "max_hidden_integer_bound": max(hidden_bounds),
        "output_integer_bound": output_bound,
        "all_boolean_arithmetic_exact": True,
    })

certify("source", s["source_W1"], s["source_b1"], s["source_Wo"], s["source_bo"])
certify("target", W1, b1, Wo, bo)

# Prepare eight non-edit neighbors for an optional EXECUTE comparison.
edit_rows = {tuple(row) for row in p}
probes = []
seen = set()
for row in p:
    for j in range(11):
        q = row.copy()
        q[j] = 1.0 - q[j]
        key = tuple(q)
        if key not in edit_rows and key not in seen:
            probes.append(q)
            seen.add(key)
np.save("/work/nonedit_probes.npy", np.asarray(probes[:8], dtype=np.float64))
print("Saved /work/answer.npz and eight non-edit probes.")
