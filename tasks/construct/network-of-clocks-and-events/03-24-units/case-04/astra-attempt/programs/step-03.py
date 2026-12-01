# WHY: Compare saved EXECUTE outputs and verify the analytic schedules against
# the program itself. No network is evaluated and no weights are changed.
import numpy as np

saved = np.load("/work/pass_1.npz")
print("Saved keys:", saved.files)
actual = saved["answer__outputs"][0]

T = 98885
t = np.arange(T, dtype=np.int64)
x1, x2, x3 = (5+t) % 8, (2+t) % 6, (13+t) % 14

def delayed_and(a, b):
    z = np.zeros(T, dtype=np.int64)
    z[1:] = a[:-1] * b[:-1]
    return z

def event_gate(events, initial, modulus):
    count = np.empty(T, dtype=np.int64)
    count[0] = initial
    count[1:] = initial + np.cumsum(events[:-1], dtype=np.int64)
    z = np.zeros(T, dtype=np.int64)
    z[1:] = events[:-1] * (count[1:] % modulus == 0)
    return z

A = delayed_and(x1 == 0, x2 == 5)
G4 = event_gate(A, 3, 6)
B = delayed_and(G4, x3 == 0)
G5 = event_gate(B, 0, 7)
G6 = event_gate(G5, 1, 7)
D = delayed_and(x1 == 7, x2 == 0)
E = delayed_and(G4, x3 == 13)

for name, event, first, period in [
    ("A", A, 4, 24),
    ("G4", G4, 53, 144),
    ("B", B, 198, 1008),
    ("G5", G5, 6247, 7056),
    ("G6", G6, 41528, 49392),
    ("D", D, 11, 24),
]:
    schedule = (t >= first) & ((t-first) % period == 0)
    assert np.array_equal(event, schedule), name
    print(name, "schedule verified against program; event count:", int(event.sum()))
assert not E.any()
print("E is zero throughout the specification horizon.")

expected = np.column_stack((-1+5*D, 3+3*G5, -3+4*E, 2*G6))
error = np.max(np.abs(actual - expected[:len(actual)]), axis=0)
print("Pass 1 checked time points:", len(actual))
print("Pass 1 maximum absolute error per output:", error.tolist())
assert np.all(error == 0)
