# WHY: Validate saved diagnostic outputs against the program; no network execution or fitting.
import numpy as np

with np.load("/work/pass_2.npz") as saved:
    observed = saved["answer__outputs"]

def reference(length, c3_initial):
    t = np.arange(length, dtype=np.int64)
    x1, x2, x3 = (5 + t) % 8, (2 + t) % 6, (c3_initial + t) % 14

    def gate(events, initial_count, modulus):
        count = initial_count + np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(events[:-1]))
        )
        result = np.zeros(length, dtype=np.int64)
        result[1:] = (events[:-1] == 1) & (count[1:] % modulus == 0)
        return result

    A = np.zeros(length, dtype=np.int64)
    A[1:] = (x1[:-1] == 0) & (x2[:-1] == 5)
    G4 = gate(A, 3, 6)

    B = np.zeros(length, dtype=np.int64)
    B[1:] = (G4[:-1] == 1) & (x3[:-1] == 0)
    G5 = gate(B, 6, 7)
    G6 = gate(G5, 6, 7)

    D = np.zeros(length, dtype=np.int64)
    E = np.zeros(length, dtype=np.int64)
    D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)
    E[1:] = (G4[:-1] == 1) & (x3[:-1] == 13)

    outputs = np.column_stack((-1 + 5*D, 3 + 3*G5, -3 + 4*E, 2*G6))
    counts = {name: int(signal.sum()) for name, signal in
              [("D", D), ("G5", G5), ("E", E), ("G6", G6)]}
    return outputs, counts

for i, c3_initial in enumerate([13, 12]):
    expected, counts = reference(observed.shape[1], c3_initial)
    error = np.abs(observed[i] - expected)
    print(f"Diagnostic {i+1}: max errors {error.max(axis=0).tolist()}")
    print("Reference event counts:", counts)
    assert np.array_equal(observed[i], expected)
