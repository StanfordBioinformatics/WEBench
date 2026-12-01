# WHY: Compare already-returned EXECUTE outputs against the program; this does not run or fit a network.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    observed = result["answer__outputs"][0]

t = np.arange(observed.shape[0], dtype=np.int64)
x1, x2, x3 = (5+t) % 7, (1+t) % 11, (3+t) % 12

A = np.zeros(t.size, dtype=np.int64)
A[1:] = (x1[:-1] == 6) & (x2[:-1] == 10)

def program_gate(trigger, initial_count, modulus):
    count = initial_count + np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(trigger[:-1]))
    )
    gate = np.zeros(t.size, dtype=np.int64)
    gate[1:] = (trigger[:-1] == 1) & (count[1:] % modulus == 0)
    return gate

G4 = program_gate(A, 4, 7)
B = np.zeros(t.size, dtype=np.int64)
B[1:] = (G4[:-1] == 1) & (x3[:-1] == 0)
G5 = program_gate(B, 2, 5)
G6 = program_gate(G5, 2, 5)

D = np.zeros(t.size, dtype=np.int64)
E = np.zeros(t.size, dtype=np.int64)
D[1:] = (x1[:-1] == 0) & (x2[:-1] == 0)
E[1:] = (G4[:-1] == 1) & (x3[:-1] == 11)

expected = np.column_stack((2*D, 3+4*E, 1+G5, -2+4*G6))
error = np.abs(observed - expected)
print("Steps compared:", observed.shape[0])
print("Maximum absolute error per output:", error.max(axis=0).tolist())
print("Entries exceeding 1e-6:", int(np.count_nonzero(error > 1e-6)))
print("Program event counts:", {
    name: int(signal.sum())
    for name, signal in [("A", A), ("G4", G4), ("B", B),
                         ("G5", G5), ("G6", G6), ("D", D), ("E", E)]
})
