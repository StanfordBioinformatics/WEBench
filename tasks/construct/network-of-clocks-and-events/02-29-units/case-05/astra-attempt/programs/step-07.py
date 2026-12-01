# WHY: Check saved EXECUTE outputs against independent program calculations for the branch-test initializations.
import numpy as np

with np.load("/work/pass_2.npz") as data:
    observed = data["answer__outputs"]

N = observed.shape[1]
t = np.arange(N, dtype=np.int64)

def delayed_and(a, b):
    out = np.zeros(N, dtype=bool)
    out[1:] = a[:-1] & b[:-1]
    return out

def program_divider(events, initial, modulus):
    count = np.empty(N, dtype=np.int64)
    count[0] = initial
    count[1:] = initial + np.cumsum(events[:-1], dtype=np.int64)
    pulse = np.zeros(N, dtype=bool)
    pulse[1:] = events[:-1] & (count[1:] % modulus == 0)
    return pulse

for sample, c3_initial in enumerate([10, 9]):
    x1, x2, x3 = (6+t) % 7, (10+t) % 11, (c3_initial+t) % 12
    A = delayed_and(x1 == 6, x2 == 10)
    G4 = program_divider(A, 6, 7)
    B = delayed_and(G4, x3 == 0)
    G5 = program_divider(B, 4, 5)
    G6 = program_divider(G5, 4, 5)
    D = delayed_and(x1 == 0, x2 == 0)
    E = delayed_and(G4, x3 == 11)
    expected = np.column_stack((2*D, 3+4*E, 1+G5, -2+4*G6))
    error = np.abs(observed[sample] - expected)
    print("Branch sample", sample)
    print("Maximum absolute errors:", error.max(axis=0).tolist())
    print("Program pulse counts:", {
        name: int(signal.sum())
        for name, signal in [("E", E), ("G5", G5), ("G6", G6)]
    })
