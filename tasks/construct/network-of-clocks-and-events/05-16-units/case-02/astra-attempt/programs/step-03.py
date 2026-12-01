# WHY: Compare saved EXECUTE outputs with the specified discrete program.
# No candidate-network evaluation or parameter selection occurs here.
import numpy as np

with np.load("/work/pass_1.npz") as saved:
    print("Saved keys:", saved.files)
    observed = saved["answer__outputs"]

def program(steps, offset5, offset6):
    t = np.arange(steps + 1, dtype=np.int64)
    x1 = (6 + t) % 8
    x2 = (3 + t) % 11
    x3 = (3 + t) % 9

    A = np.zeros(steps + 1, dtype=np.int64)
    A[1:] = (x1[:-1] == 0) & (x2[:-1] == 10)

    G4 = np.zeros_like(A)
    G4[1:] = A[:-1] * ((1 + np.cumsum(A[:-1])) % 7 == 0)

    B = np.zeros_like(A)
    B[1:] = G4[:-1] * (x3[:-1] == 8)

    G5 = np.zeros_like(A)
    G5[1:] = B[:-1] * ((offset5 + np.cumsum(B[:-1])) % 5 == 0)

    G6 = np.zeros_like(A)
    G6[1:] = G5[:-1] * ((offset6 + np.cumsum(G5[:-1])) % 6 == 0)

    D = np.zeros_like(A)
    D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)

    E = np.zeros_like(A)
    E[1:] = G4[:-1] * (x3[:-1] == 0)

    return np.column_stack((1 + 4*D, 3 + 3*G6, 3 + 5*E, 1 + 5*G5)), {
        "D": int(D.sum()), "G6": int(G6.sum()),
        "E": int(E.sum()), "G5": int(G5.sum())
    }

for i, (name, offset5, offset6) in enumerate([
    ("submitted h0", 1, 0),
    ("alternate divider phases", 4, 5),
]):
    expected, counts = program(4096, offset5, offset6)
    error = np.abs(observed[i] - expected)
    print(name)
    print("  maximum absolute error:", float(error.max()))
    print("  mismatched entries:", int(np.count_nonzero(error)))
    print("  program output-event counts:", counts)
    assert np.array_equal(observed[i], expected)
