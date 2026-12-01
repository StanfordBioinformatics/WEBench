# WHY: Check saved EXECUTE outputs against the program, and independently
# verify the algebraic event reduction over the complete grading horizon.
import numpy as np

t = np.arange(323501, dtype=np.int64)

def delay(events):
    result = np.zeros(events.shape, dtype=bool)
    result[1:] = events[:-1]
    return result

def program_gate(events, initial, modulus):
    counts = np.empty(events.size, dtype=np.int64)
    counts[0] = initial
    counts[1:] = initial + np.cumsum(events[:-1], dtype=np.int64)
    return delay(events) & (counts % modulus == 0)

C1 = (5 + t) % 7
C2 = (1 + t) % 11
C3 = (3 + t) % 12
A = delay((C1 == 6) & (C2 == 10))
G4 = program_gate(A, 4, 7)
B = delay(G4 & (C3 == 0))
G5 = program_gate(B, 2, 5)
G6 = program_gate(G5, 2, 5)
D = delay((C1 == 0) & (C2 == 0))
E = delay(G4 & (C3 == 11))

for name, events, first, period in [
    ("D", D, 66, 77),
    ("E", E, 4533, 6468),
    ("G5", G5, 16931, 32340),
    ("G6", G6, 81612, 161700),
]:
    formula = (t >= first) & ((t - first) % period == 0)
    assert np.array_equal(events, formula), name
    print(f"{name}: program/formula agreement at all {t.size} times; "
          f"{np.count_nonzero(events)} events")

expected = np.column_stack([
    2 * D, 3 + 4 * E, 1 + G5, -2 + 4 * G6
]).astype(np.float64)

with np.load("/work/pass_1.npz") as result:
    observed = result["answer__outputs"][0]

assert observed.shape == (4097, 4)
error = np.max(np.abs(observed - expected[:4097]))
print("Pass 1 maximum absolute output error:", float(error))
assert error == 0
print("No submitted weights were changed.")
