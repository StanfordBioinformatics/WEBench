# WHY: Check target-program arithmetic and analyze saved EXECUTE outputs without running a network.
import numpy as np

T = 174821
t = np.arange(T, dtype=np.int64)
z1, m1 = t % 12 == 0, t % 12 == 11
z2, m2 = (t + 4) % 8 == 0, (t + 4) % 8 == 7
z3, m3 = t % 13 == 0, t % 13 == 12

def delayed_and(a, b):
    out = np.zeros(T, dtype=bool)
    out[1:] = a[:-1] & b[:-1]
    return out

def gate(trigger, initial_count, modulus):
    counts = np.empty(T, dtype=np.int64)
    counts[0] = initial_count
    counts[1:] = initial_count + np.cumsum(trigger[:-1], dtype=np.int64)
    out = np.zeros(T, dtype=bool)
    out[1:] = trigger[:-1] & (counts[1:] % modulus == 0)
    return out

A = delayed_and(z1, z2)
G4 = gate(A, 4, 8)
B = delayed_and(G4, m3)
G5 = gate(B, 3, 5)
G6 = gate(G5, 3, 7)
D = delayed_and(m1, m2)
E = delayed_and(G4, z3)

signals = [D, E, G5, G6]
names = ["D", "E", "G5", "G6"]
firsts = [12, 1431, 3160, 40601]
periods = [24, 2496, 12480, 87360]
for name, signal, first, period in zip(names, signals, firsts, periods):
    events = np.flatnonzero(signal)
    assert np.array_equal(events, np.arange(first, T, period))
    print(f"Program-only schedule check: {name}, first={events[0]}, period={period}, events={len(events)}")

with np.load("/work/pass_1.npz") as data:
    key = next(k for k in data.files if "outputs" in k)
    observed = data[key]
assert observed.shape == (2, 4097, 4)

target = np.column_stack([
    -2 + 4*D[:4097].astype(np.int64),
    5*E[:4097].astype(np.int64),
    -2 + G5[:4097].astype(np.int64),
    -2 + 2*G6[:4097].astype(np.int64),
])
error = np.max(np.abs(observed[0] - target))
print("Pass 1, submitted h0: maximum absolute error =", float(error))
assert error == 0

baseline = np.array([-2, 0, -2, -2])
for j, name in enumerate(names):
    events = np.flatnonzero(observed[1, :, j] != baseline[j])
    print(f"Pass 1, boundary input, {name}: first event steps={events[:4].tolist()}, "
          f"event count={len(events)}, observed values={np.unique(observed[1, :, j]).tolist()}")
