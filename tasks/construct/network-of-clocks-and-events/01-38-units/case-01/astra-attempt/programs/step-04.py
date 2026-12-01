# WHY: Measure the fixed candidate's output error using saved EXECUTE results and the program definition.
import numpy as np

with np.load("/work/pass_1.npz") as saved:
    print("Saved keys:", saved.files)
    actual = saved["answer__outputs"][0]

N = actual.shape[0]
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = t % 12, (4 + t) % 8, t % 13

def delayed_and(a, b):
    result = np.zeros(N, dtype=np.int64)
    result[1:] = a[:-1] * b[:-1]
    return result

def program_divider(events, modulus, phase):
    n = np.empty(N, dtype=np.int64)
    n[0] = phase
    n[1:] = phase + np.cumsum(events[:-1])
    result = np.zeros(N, dtype=np.int64)
    result[1:] = events[:-1] * (n[1:] % modulus == 0)
    return result

A = delayed_and(x1 == 0, x2 == 0)
G4 = program_divider(A, 8, 4)
B = delayed_and(G4, x3 == 12)
G5 = program_divider(B, 5, 3)
G6 = program_divider(G5, 7, 3)
D = delayed_and(x1 == 11, x2 == 7)
E = delayed_and(G4, x3 == 0)

expected = np.column_stack((-2 + 4*D, 5*E, -2 + G5, -2 + 2*G6))
errors = np.abs(actual - expected)
print("Compared steps:", 0, "through", N - 1)
print("Maximum absolute errors by output:", errors.max(axis=0))
print("Exact array equality:", np.array_equal(actual, expected))
print("Program pulse counts D, E, G5, G6:", [int(a.sum()) for a in (D, E, G5, G6)])
assert np.array_equal(actual, expected)
