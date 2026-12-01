# WHY: Analyze EXECUTE results and verify the program's periodic reduction;
# no network recurrence is evaluated and no weights are changed.
import numpy as np

t = np.arange(258821, dtype=np.int64)
x1, x2, x3 = (5+t) % 11, (2+t) % 6, (7+t) % 10

def delay(signal):
    result = np.zeros_like(signal)
    result[1:] = signal[:-1]
    return result

def event_gate(signal, initial_count, modulus):
    count_before = np.empty(t.size, dtype=np.int64)
    count_before[0] = initial_count
    count_before[1:] = initial_count + np.cumsum(signal[:-1], dtype=np.int64)
    return delay(signal) & (count_before % modulus == 0)

A = delay((x1 == 10) & (x2 == 5))
G4 = event_gate(A, 5, 7)
B = delay(G4 & (x3 == 0))
G5 = event_gate(B, 6, 8)
G6 = event_gate(G5, 4, 7)
D = delay((x1 == 0) & (x2 == 0))
E = delay(G4 & (x3 == 9))

assert not E.any()
for name, signal, period, first in [
    ("D", D, 66, 29),
    ("G5", G5, 18480, 4255),
    ("G6", G6, 129360, 41216),
]:
    periodic = (t >= first) & ((t-first) % period == 0)
    assert np.array_equal(signal, periodic)
    print(name, "program events:", np.flatnonzero(signal)[:8].tolist(),
          "total:", int(signal.sum()))

target = np.column_stack((1+2*E, G6, 2+5*G5, 2+4*D))
with np.load("/work/pass_1.npz") as result:
    print("EXECUTE result keys:", result.files)
    outputs = result["answer__outputs"][0]
error = np.abs(outputs - target[:outputs.shape[0]])
print("Pass 1 tested steps:", outputs.shape[0])
print("Maximum absolute error by output:", error.max(axis=0).tolist())
assert error.max() <= 1e-6
print("Full-horizon program reduction verified; network test covers steps 0..4096.")
