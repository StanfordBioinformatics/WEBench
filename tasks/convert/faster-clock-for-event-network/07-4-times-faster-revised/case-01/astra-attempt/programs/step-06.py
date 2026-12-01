# WHY: Compare existing EXECUTE results and inspect the submitted file;
# this does not run a network or fit weights.
import numpy as np

with np.load("/work/pass_1.npz") as p:
    print("Pass 1 keys:", p.files)
    source = p["source__outputs"][0]
with np.load("/work/pass_2.npz") as p:
    print("Pass 2 keys:", p.files)
    target = p["answer__outputs"][0]

required = source[::4]
observed = target[:len(required)]
error = np.abs(observed-required)
print("Compared target steps:", 0, "through", len(required)-1)
print("Maximum absolute error:", float(error.max()))
print("All compared entries exactly equal:", bool(np.array_equal(observed, required)))

baseline = np.asarray(W["c"])
for name, outputs in [("source/pass_1", source), ("target/pass_2", target)]:
    print(name)
    for j in range(4):
        events = np.flatnonzero(outputs[:,j] != baseline[j])
        print(" output", j, "non-baseline steps:", events.tolist(),
              "observed increments:", np.unique(outputs[events,j]-baseline[j]).tolist())

with np.load("/work/answer.npz") as f:
    assert set(f.files) == {"W","b","V","c","h0"}
    shapes = {"W":(8,8),"b":(8,),"V":(4,8),"c":(4,),"h0":(8,)}
    for name, shape in shapes.items():
        a = f[name]
        assert a.shape == shape and a.dtype == np.float64
        assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e12
        assert np.all(a == np.round(a))
print("Static schema, magnitude, and integer-valued parameter assertions passed.")
