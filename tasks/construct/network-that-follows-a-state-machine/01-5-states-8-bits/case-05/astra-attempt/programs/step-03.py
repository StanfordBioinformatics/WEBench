# WHY: Compile the stated delay-line/two-phase mechanism directly from program weights,
# and prepare Boolean inputs for EXECUTE. No candidate network is evaluated here.
import numpy as np

p = np.load("/work/program.npz")
E, offset = p["encoding"], p["offset"]
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]

assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Hidden blocks: delay 0:16, state 16:21, zero branch 21:26, one branch 26:31.
A = np.zeros((8, 31), dtype=np.float64)
A[np.arange(8), 2 * np.arange(8)] = 1.0
base = np.zeros(31, dtype=np.float64)
base[16:21] = initial
U = np.linalg.solve(E, A)
c = base - offset @ U

R = np.zeros((31, 31), dtype=np.float64)
b = np.zeros(31, dtype=np.float64)
R[np.arange(1, 16), np.arange(15)] = 1.0
for i in range(5):
    R[16 + i, 21 + i] = 1.0
    R[16 + i, 26 + i] = 1.0
R[0, 21:26] = -1.0
R[0, 26:31] = 1.0
b[26:31] = -1.0
R[21:26, 16:21] = T0
R[26:31, 16:21] = T1

V = np.zeros((31, 1), dtype=np.float64)
V[16:21, 0] = accept
d = np.zeros(1, dtype=np.float64)
np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

print("Encoding coefficient residual:", np.max(np.abs(E @ U - A)))
print("Encoding offset residual:", np.max(np.abs(offset @ U + c - base)))
print("Parameter count:", sum(a.size for a in (U, c, R, b, V, d)))

inputs = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.float64)
np.save("/work/all_inputs.npy", inputs)
for batch in range(16):
    np.save(f"/work/input_{batch:02d}.npy", inputs[16*batch:16*(batch+1)])
print("Saved fixed compiler output and 16 batches covering all 256 Boolean inputs.")
