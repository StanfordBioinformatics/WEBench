# WHY: Compare saved EXECUTE outputs with the specification, and verify the
# previously derived event schedules using only the program's equations.
import numpy as np

T = 258820
t = np.arange(T + 1, dtype=np.int64)
x1, x2, x3 = (5 + t) % 11, (2 + t) % 6, (7 + t) % 10

def delay(signal):
    result = np.zeros_like(signal)
    result[1:] = signal[:-1]
    return result

def event_gate(signal, initial, modulus):
    count = initial + np.cumsum(delay(signal), dtype=np.int64)
    return delay(signal) & (count % modulus == 0)

A = delay((x1 == 10) & (x2 == 5))
G4 = event_gate(A, 5, 7)
B = delay(G4 & (x3 == 0))
G5 = event_gate(B, 6, 8)
G6 = event_gate(G5, 4, 7)
D = delay((x1 == 0) & (x2 == 0))
E = delay(G4 & (x3 == 9))

for name, signal, first, period in [
    ("D", D, 29, 66),
    ("G4", G4, 95, 462),
    ("B", B, 1944, 2310),
    ("G5", G5, 4255, 18480),
    ("G6", G6, 41216, 129360),
]:
    schedule = (t >= first) & ((t - first) % period == 0)
    mismatches = np.count_nonzero(signal != schedule)
    print(f"{name}: schedule mismatches={mismatches}, events={signal.sum()}")
    assert mismatches == 0
assert not E.any()
print("E is identically zero over the full specification horizon.")

with np.load("/work/pass_1.npz") as saved:
    observed = saved["answer__outputs"][0]

n = observed.shape[0]
expected = np.column_stack([
    1 + 2 * E[:n],
    G6[:n],
    2 + 5 * G5[:n],
    2 + 4 * D[:n],
])
errors = np.max(np.abs(observed - expected), axis=0)
print("Pass 1 checked steps:", n)
print("Pass 1 maximum absolute errors by output:", errors.tolist())
assert np.all(errors == 0)
