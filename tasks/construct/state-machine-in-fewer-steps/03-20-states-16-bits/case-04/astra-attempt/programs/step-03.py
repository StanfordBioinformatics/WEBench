# WHY: Validate the finite-state structure and measure encoding conditioning;
# these are calculations on supplied weights only.
import numpy as np

for name, a in W.items():
    a = np.asarray(a)
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "finite=", bool(np.isfinite(a).all()))

T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
s0 = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])

assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1
assert np.all((accept == 0) | (accept == 1))
print("One-hot and binary structure verified.")
print("Initial state index:", int(np.argmax(s0)))
print("Encoding condition number (2-norm):", np.linalg.cond(E))
print("Encoding maximum absolute entry:", np.abs(E).max())
print("Offset maximum absolute entry:", np.abs(W["offset"]).max())
