# WHY: Analyze saved EXECUTE outputs against the program with explicitly
# changed initial counts; this neither executes nor changes the network.
import numpy as np

with np.load("/work/pass_2.npz") as data:
    observed = data["answer__outputs"]

N = observed.shape[1]
t = np.arange(N, dtype=np.int64)

def delayed_and(left, right):
    out = np.zeros(N, dtype=np.int64)
    out[1:] = left[:-1] * right[:-1]
    return out

def program_event_counter(event, initial, modulus):
    count = np.empty(N, dtype=np.int64)
    count[0] = initial
    count[1:] = initial + np.cumsum(event[:-1], dtype=np.int64)
    out = np.zeros(N, dtype=np.int64)
    out[1:] = event[:-1] * (count[1:] % modulus == 0)
    return out

for sample, c3_initial in enumerate((8, 7)):
    x1 = (10 + t) % 11
    x2 = (5 + t) % 6
    x3 = (c3_initial + t) % 10
    A = delayed_and(x1 == 10, x2 == 5)
    G4 = program_event_counter(A, 6, 7)
    B = delayed_and(G4, x3 == 0)
    G5 = program_event_counter(B, 7, 8)
    G6 = program_event_counter(G5, 6, 7)
    D = delayed_and(x1 == 0, x2 == 0)
    E = delayed_and(G4, x3 == 9)
    expected = np.column_stack((1 + 2*E, G6, 2 + 5*G5, 2 + 4*D))
    error = np.abs(observed[sample] - expected)
    print(f"Sample {sample}: max error {float(error.max())}, "
          f"mismatching entries {int(np.count_nonzero(error))}")
    print("Event counts (E, G6, G5, D):",
          [int(v.sum()) for v in (E, G6, G5, D)])
