# WHY: Analyze Pass 2 against the program with the explicitly chosen diagnostic initializations; no network is run or fitted.
import numpy as np

with np.load("/work/pass_2.npz") as result:
    actual = result["answer__outputs"]

t = np.arange(actual.shape[1], dtype=np.int64)

def delayed_and(left, right):
    out = np.zeros(len(t), dtype=np.int64)
    out[1:] = left[:-1] * right[:-1]
    return out

def event_counter(source, seed, modulus):
    out = np.zeros(len(t), dtype=np.int64)
    counts = seed + np.cumsum(source[:-1], dtype=np.int64)
    out[1:] = source[:-1] * (counts % modulus == 0)
    return out

for sample, c3_initial in enumerate([5, 6]):
    x1, x2, x3 = (5+t) % 7, (1+t) % 11, (c3_initial+t) % 12
    A = delayed_and(x1 == 6, x2 == 10)
    G4 = event_counter(A, 6, 7)
    B = delayed_and(G4, x3 == 0)
    G5 = event_counter(B, 4, 5)
    G6 = event_counter(G5, 4, 5)
    D = delayed_and(x1 == 0, x2 == 0)
    E = delayed_and(G4, x3 == 11)
    expected = np.column_stack([2*D, 3+4*E, 1+G5, -2+4*G6])
    print("Diagnostic", sample,
          "max errors:", np.abs(actual[sample] - expected).max(axis=0).tolist(),
          "event counts (D,E,G5,G6):",
          [int(s.sum()) for s in [D, E, G5, G6]])
    assert np.array_equal(actual[sample], expected)

print("Both diagnostic runs match exactly; no weights were changed.")
