# WHY: Construct an algebraically equivalent merged head using always-active units
# and the identity relu(z) - relu(-z) = z; create independent verification inputs.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fc1_w = np.zeros((64,128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((15,64), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)

linear = np.zeros((15,128), dtype=np.float64)
cursor = 0
for prefix, start, k in (("A",0,7), ("B",7,8)):
    U = np.asarray(W[prefix+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[prefix+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[prefix+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[prefix+"_fc2_b"], dtype=np.float64)
    active = (U.min(axis=1) >= 0) & (b >= 0)
    remaining = np.flatnonzero(~active)
    count = len(remaining)
    fc1_w[cursor:cursor+count] = U[remaining]
    fc1_b[cursor:cursor+count] = b[remaining]
    fc2_w[start:start+k,cursor:cursor+count] = V[:,remaining]
    linear[start:start+k] = V[:,active] @ U[active]
    fc2_b[start:start+k] = c + V[:,active] @ b[active]
    cursor += count
    print(prefix, "always-active:", int(active.sum()),
          "retained nonlinear:", remaining.tolist())

for row in range(15):
    fc1_w[cursor] = linear[row]
    fc1_w[cursor+1] = -linear[row]
    fc2_w[row,cursor] = 1.0
    fc2_w[row,cursor+1] = -1.0
    cursor += 2

assert cursor == 63
answer = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, value in answer.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    print(name, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **answer)
print("Used units:", cursor, "; zero padding units:", 64-cursor)
print("Max float32 rounding of folded linear coefficients:",
      np.max(np.abs(linear.astype(np.float32).astype(np.float64)-linear)))

# These are only inputs for EXECUTE, not evaluated here.
rng = np.random.default_rng(1707)
probes = np.zeros((5,3,64,64), dtype=np.float32)
probes[1] = -2.0
probes[2] = 2.0
probes[3] = rng.uniform(-2.0,2.0,size=(3,64,64))
yy, xx = np.mgrid[:64,:64]
probes[4,0] = 2.0*np.sin(xx/9.0)
probes[4,1] = 2.0*np.cos(yy/11.0)
probes[4,2] = 2.0*np.sin((xx+yy)/13.0)
np.save("/work/probes.npy", probes)
