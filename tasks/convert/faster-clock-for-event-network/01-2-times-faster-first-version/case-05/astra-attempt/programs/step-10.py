# WHY: Compare recorded outputs, then construct explicit starting-state probes
# from the fixed clock design. No network is evaluated and no weights are fitted.
import numpy as np
from math import lcm
from sympy.ntheory.modular import crt

with np.load("/work/pass_1.npz") as z:
    source = z["source__outputs"][0]
with np.load("/work/pass_3.npz") as z:
    target = z["answer__outputs"][0]
err = np.abs(target[:513] - source[::2])
print("Initial-run comparison, target steps 0..512:")
print("maximum error per output:", err.max(axis=0))
print("mismatching entries:", np.count_nonzero(err > 1e-6))

# Explicit, independent source starts: normalized event count 7 and slow
# count 5, with several clock phases and matching/nonmatching period-7 wraps.
settings = [(5, 6, 1), (5, 6, 2),
            (11, 10, 4), (11, 10, 5),
            (0, 0, 4), (0, 0, 5)]
source_starts, target_starts = [], []
for a, b, c7 in settings:
    s = np.array(W["h0"], dtype=np.float64, copy=True)
    s[5], s[3], s[19] = 8*a, 8*b, c7
    s[15], s[18] = 7/8, 5*8
    source_starts.append(s)

    e_phase = int(crt([13, 12], [12-a, 11-b])[0]) + 1
    q_phase = e_phase + 1  # Initial event count is 7 of 8.
    f_phase = q_phase + 1  # Initial slow count is 5 of 6.
    d_phase = int(crt([1248, 7], [q_phase, (-c7) % 7])[0]) + 1
    phases = np.array([e_phase, f_phase, d_phase], dtype=np.int64)
    assert np.all(phases % 2 == 0)
    phases //= 2
    t = np.zeros(20, dtype=np.float64)
    t[[0, 2, 4]] = np.array([78, 3744, 4368]) - phases
    target_starts.append(t)
    print("Probe clock parameters:", (a, b, c7), "pulse phases:", phases)

np.save("/work/source_probes.npy", np.array(source_starts))
np.save("/work/candidate_probes.npy", np.array(target_starts))
