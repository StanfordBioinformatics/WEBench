# WHY: Compare EXECUTE Pass 1 with the specified program; no network execution
# or weight selection occurs here.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    observed = data["answer__outputs"][0]

N = observed.shape[0]
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = (5 + t) % 11, (2 + t) % 6, (7 + t) % 10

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

A = delayed_and(x1 == 10, x2 == 5)
G4 = program_event_counter(A, 5, 7)
B = delayed_and(G4, x3 == 0)
G5 = program_event_counter(B, 6, 8)
G6 = program_event_counter(G5, 4, 7)
D = delayed_and(x1 == 0, x2 == 0)
E = delayed_and(G4, x3 == 9)

expected = np.column_stack((1 + 2*E, G6, 2 + 5*G5, 2 + 4*D))
error = np.abs(observed - expected)
print("Compared steps 0 through", N - 1)
print("Maximum absolute error:", float(error.max()))
print("Mismatching entries:", int(np.count_nonzero(error)))
print("Observed program event counts (E, G6, G5, D):",
      [int(v.sum()) for v in (E, G6, G5, D)])
np.savez("/work/pass_1_comparison.npz",
         max_absolute_error=np.array(error.max()),
         mismatching_entries=np.array(np.count_nonzero(error)),
         compared_steps=np.array(N))
