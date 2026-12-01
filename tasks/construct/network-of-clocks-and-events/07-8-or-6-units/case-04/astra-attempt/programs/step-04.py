# WHY: Verify the program simplification and analyze saved EXECUTE results.
# The submitted weights remain unchanged; no network is executed here.
import numpy as np

T = 98884
t = np.arange(T + 1, dtype=np.int64)
C1, C2, C3 = (5+t) % 8, (2+t) % 6, (13+t) % 14

A = np.zeros(T+1, dtype=bool)
A[1:] = (C1[:-1] == 0) & (C2[:-1] == 5)

G4 = np.zeros(T+1, dtype=bool)
G4[1:] = A[:-1] & ((3 + np.cumsum(A[:-1], dtype=np.int64)) % 6 == 0)

B = np.zeros(T+1, dtype=bool)
B[1:] = G4[:-1] & (C3[:-1] == 0)

G5 = np.zeros(T+1, dtype=bool)
G5[1:] = B[:-1] & (np.cumsum(B[:-1], dtype=np.int64) % 7 == 0)

G6 = np.zeros(T+1, dtype=bool)
G6[1:] = G5[:-1] & ((1 + np.cumsum(G5[:-1], dtype=np.int64)) % 7 == 0)

D = np.zeros(T+1, dtype=bool)
D[1:] = (C1[:-1] == 7) & (C2[:-1] == 0)
E = np.zeros(T+1, dtype=bool)
E[1:] = G4[:-1] & (C3[:-1] == 13)

for name, events, first, period in [
    ("A", A, 4, 24),
    ("G4", G4, 53, 144),
    ("B", B, 198, 1008),
    ("D", D, 11, 24),
    ("G5", G5, 6247, 7056),
    ("G6", G6, 41528, 49392),
]:
    formula = (t >= first) & ((t-first) % period == 0)
    assert np.array_equal(events, formula), name
    indices = np.flatnonzero(events)
    print(name, "schedule verified;", len(indices),
          "events; first =", indices[0], "last =", indices[-1])
assert not E.any()
print("E is identically zero through", T)

target = np.column_stack((-1+5*D, 3+3*G5, -3+4*E, 2*G6))
with np.load("/work/pass_1.npz") as data:
    print("EXECUTE archive keys:", data.files)
    outputs = data["answer__outputs"]

error = np.max(np.abs(outputs[0] - target[:outputs.shape[1]]))
print("Pass 1, submitted h0: maximum absolute error =", error)
assert error == 0

baseline = np.array([-1, 3, -3, 0])
for j in range(4):
    indices = np.flatnonzero(outputs[1, :, j] != baseline[j])
    print("Near-boundary input, output", j,
          "event count =", len(indices),
          "first event times =", indices[:5].tolist(),
          "observed values =", np.unique(outputs[1, :, j]).tolist())
