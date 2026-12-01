# WHY: Compare EXECUTE outputs against an independent implementation of the specified program; no network is evaluated here.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    print("Result keys:", result.files)
    actual = result["answer__outputs"][0]

t = np.arange(actual.shape[0], dtype=np.int64)
x1, x2, x3 = (5+t) % 7, (1+t) % 11, (3+t) % 12
max1, max2, max3 = (x1 == 6), (x2 == 10), (x3 == 11)
zero1, zero2, zero3 = (x1 == 0), (x2 == 0), (x3 == 0)

def delayed_and(left, right):
    result = np.zeros(len(t), dtype=np.int64)
    result[1:] = left[:-1] * right[:-1]
    return result

def event_counter(source, seed, modulus):
    result = np.zeros(len(t), dtype=np.int64)
    counts = seed + np.cumsum(source[:-1], dtype=np.int64)
    result[1:] = source[:-1] * (counts % modulus == 0)
    return result

A = delayed_and(max1, max2)
G4 = event_counter(A, 4, 7)
B = delayed_and(G4, zero3)
G5 = event_counter(B, 2, 5)
G6 = event_counter(G5, 2, 5)
D = delayed_and(zero1, zero2)
E = delayed_and(G4, max3)
expected = np.column_stack([2*D, 3+4*E, 1+G5, -2+4*G6])

error = np.abs(actual - expected)
print("Steps compared:", len(t))
print("Maximum absolute errors per output:", error.max(axis=0).tolist())
print("Nonbaseline event counts (D, E, G5, G6):",
      [int(signal.sum()) for signal in [D, E, G5, G6]])
assert np.array_equal(actual, expected)
print("Pass 1 matches exactly. Submitted weights were not changed.")
