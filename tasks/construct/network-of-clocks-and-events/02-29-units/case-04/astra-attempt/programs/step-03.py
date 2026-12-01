# WHY: Evaluate only the specified program and compare it with saved EXECUTE
# outputs. Prepare independent probe inputs; do not simulate the neural network.
import numpy as np
from pathlib import Path

source = '''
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
'''
Path("/work/reference.py").write_text(source)
namespace = {}
exec(source, namespace)
reference = namespace["reference"]

with np.load("/work/pass_1.npz") as saved:
    print("Pass 1 keys:", saved.files)
    observed = saved["answer__outputs"][0]

expected, _ = reference(4096)
errors = np.abs(observed - expected)
print("Pass 1 max absolute error:", float(errors.max()))
print("Pass 1 mismatched scalar outputs:", int(np.count_nonzero(errors)))

# Specification-only calculation: identify events outside EXECUTE's horizon.
_, full_signals = reference(98884)
print("Full-program G5 pulse count:", int(full_signals["G5"].sum()))
print("Full-program G6 pulse steps:", np.flatnonzero(full_signals["G6"]).tolist())

# These are directly specified alternative initializations, not later network states.
with np.load("/work/answer.npz") as net:
    base = net["h0"].copy()
probes = np.stack([base.copy(), base.copy()])
probes[0, 13] = 6  # G5 initial count residue
probes[0, 15] = 6  # G6 initial count residue
probes[1, 6] = 12  # C3 initial counter value
probes[1, 8] = 0   # C3 initial top hinge for value 12
np.save("/work/probes.npy", probes)
print("Saved two independent probe initializations.")
