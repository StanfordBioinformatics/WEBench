# WHY: Restore missing orbit members in proven damaged slots and verify the required weight properties exactly.
import numpy as np

d = np.load("/work/given.npz")
a = np.load("/work/orbit_analysis.npz")
original_A, original_b = d["W1"], d["b1"]
A, b = original_A.copy(), original_b.copy()
v = d["W2"][0]
damaged = a["damaged"]
available = set(damaged.tolist())

for r, c, s in zip(a["missing_R"], a["missing_C"], a["missing_S"]):
    u = min(u for u in available if np.sign(v[u]) == s)
    A[u] = r / abs(v[u])
    b[u] = c / abs(v[u])
    available.remove(u)
    print(f"Repaired unit {u}: output sign {s:+d}, scale-free bias {c}")
assert not available

changed = np.flatnonzero(np.any(A != original_A, axis=1) | (b != original_b))
assert np.array_equal(changed, damaged)
intact = np.setdiff1d(np.arange(len(v)), damaged)
assert A[intact].tobytes() == original_A[intact].tobytes()
assert b[intact].tobytes() == original_b[intact].tobytes()

R = np.abs(v[:, None]) * A
C = np.abs(v) * b
assert np.all(np.any(A != 0, axis=1))
unsigned_states = {(float(C[u]), tuple(R[u])) for u in range(len(v))}
assert len(unsigned_states) == len(v)
signed_states = {
    (int(np.sign(v[u])), float(C[u]), tuple(R[u]))
    for u in range(len(v))
}
closure_checks = 0
for u in range(len(v)):
    for P in a["powers"]:
        assert (int(np.sign(v[u])), float(C[u]), tuple(R[u] @ P)) in signed_states
        closure_checks += 1

assert A.shape == (38, 18) and b.shape == (38,)
assert A.dtype == b.dtype == np.dtype("float64")
assert np.all(np.isfinite(A)) and np.all(np.isfinite(b))
assert np.max(np.abs(A)) <= 1e6 and np.max(np.abs(b)) <= 1e6
np.savez("/work/answer.npz", W1=A, b1=b)
print("Changed indices:", changed.tolist())
print("Exact orbit-closure checks passed:", closure_checks)
print("Nonzero rows, uniqueness, and unchanged intact units verified.")
print("Saved /work/answer.npz")
