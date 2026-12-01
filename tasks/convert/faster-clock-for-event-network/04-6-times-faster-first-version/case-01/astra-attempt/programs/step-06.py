# WHY: Compare recorded executions and verify algebraic re-clocking identities without simulation or fitting.
import numpy as np
import json, math
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Recorded keys:", sfile.files, tfile.files)
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
sampled = s[::6]
error = np.abs(t[:len(sampled)] - sampled)
print("Compared target steps:", len(sampled))
print("Maximum absolute error:", float(error.max()))
print("Exact equality:", bool(np.array_equal(t[:len(sampled)], sampled)))
print("Measured source non-baseline indices:",
      [np.flatnonzero(s[:,j] != s[0,j]).tolist() for j in range(4)])
print("Measured target non-baseline indices:",
      [np.flatnonzero(t[:,j] != t[0,j]).tolist() for j in range(4)])
assert np.array_equal(t[:len(sampled)], sampled)

with open("/work/clock_design.json") as f:
    design = json.load(f)
for name in ("E","F","Q"):
    L,a = design["source_pulses"][name]
    M,d = design["target_pulses"][name]
    assert M == L // math.gcd(6,L)
    assert (6*d-a) % L == 0
    assert 0 <= a < L and 0 <= d < M
    print(name, "re-clocking congruence verified")

a = np.load("/work/answer.npz")
assert set(a.files) == {"W","b","V","c","h0"}
for key in a.files:
    assert a[key].dtype == np.float64
    assert np.isfinite(a[key]).all()
    assert np.max(np.abs(a[key])) <= 1e12
print("All candidate coefficients are bounded float64 integers:",
      all(np.array_equal(a[key], np.rint(a[key])) for key in a.files))
