
import numpy as np

def reference(steps, phase3=13, offsets=(3, 0, 1)):
    t = np.arange(steps + 1, dtype=np.int64)
    x1 = (5 + t) % 8
    x2 = (2 + t) % 6
    x3 = (phase3 + t) % 14
    A, G4, B, G5, G6, D, E = [
        np.zeros(steps + 1, dtype=np.int64) for _ in range(7)
    ]
    A[1:] = (x1[:-1] == 0) & (x2[:-1] == 5)
    G4[1:] = (A[:-1] == 1) & (
        (offsets[0] + np.cumsum(A[:-1])) % 6 == 0
    )
    B[1:] = (G4[:-1] == 1) & (x3[:-1] == 0)
    G5[1:] = (B[:-1] == 1) & (
        (offsets[1] + np.cumsum(B[:-1])) % 7 == 0
    )
    G6[1:] = (G5[:-1] == 1) & (
        (offsets[2] + np.cumsum(G5[:-1])) % 7 == 0
    )
    D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)
    E[1:] = (G4[:-1] == 1) & (x3[:-1] == 13)
    outputs = np.column_stack((-1 + 5*D, 3 + 3*G5, -3 + 4*E, 2*G6))
    signals = dict(A=A, G4=G4, B=B, G5=G5, G6=G6, D=D, E=E)
    return outputs.astype(np.float64), signals
