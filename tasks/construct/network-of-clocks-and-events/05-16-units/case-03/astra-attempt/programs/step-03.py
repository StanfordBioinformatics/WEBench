# WHY: Audit the fixed timing derivation against the program, and analyze EXECUTE outputs.
import numpy as np

T = 258820
t = np.arange(T + 1, dtype=np.int64)
x1, x2, x3 = (5+t)%11, (2+t)%6, (7+t)%10
max1, max2, max3 = x1 == 10, x2 == 5, x3 == 9
zero1, zero2, zero3 = x1 == 0, x2 == 0, x3 == 0

def delayed_and(a, b):
    out = np.zeros(T+1, dtype=np.int64)
    out[1:] = a[:-1] & b[:-1]
    return out

def event_gate(events, initial, modulus):
    count = np.empty(T+1, dtype=np.int64)
    count[0] = initial
    count[1:] = initial + np.cumsum(events[:-1])
    out = np.zeros(T+1, dtype=np.int64)
    out[1:] = events[:-1] & (count[1:] % modulus == 0)
    return out

A = delayed_and(max1, max2)
G4 = event_gate(A, 5, 7)
B = delayed_and(G4, zero3)
G5 = event_gate(B, 6, 8)
G6 = event_gate(G5, 4, 7)
D = delayed_and(zero1, zero2)
E = delayed_and(G4, max3)
program = np.column_stack((1+2*E, G6, 2+5*G5, 2+4*D))

def schedule(first, period):
    return ((t >= first) & ((t-first) % period == 0)).astype(np.int64)

reduced = np.column_stack((
    np.ones(T+1, dtype=np.int64),
    schedule(41216, 129360),
    2 + 5*schedule(4255, 18480),
    2 + 4*schedule(29, 66)
))
print("Full-horizon program/reduction disagreements:",
      np.count_nonzero(program != reduced))

with np.load("/work/pass_1.npz") as data:
    print("EXECUTE result keys:", data.files)
    observed = data["answer__outputs"]
print("Pass 1, submitted h0, max absolute error:",
      np.max(np.abs(observed[0] - program[:4097])))

baseline = np.array([1, 0, 2, 2])
for sample in (1, 2):
    print("Boundary sample", sample)
    for j in range(4):
        indices = np.flatnonzero(observed[sample, :, j] != baseline[j])
        print(" output", j, "values", np.unique(observed[sample, :, j]).tolist(),
              "first event indices", indices[:8].tolist())
