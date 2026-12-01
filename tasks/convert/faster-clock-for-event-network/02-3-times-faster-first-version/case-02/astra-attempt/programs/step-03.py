# WHY: Algebraically normalize the relevant weights and synthesize three reclocked
# pulse generators from clock congruences; no network trajectories are evaluated.
import numpy as np
import json
from sympy.ntheory.modular import crt

s = np.load("/work/source_weights.npz")
idx = [10, 3, 15, 14, 2, 1, 6, 9, 13, 5, 0, 4]
names = ["a", "pa", "b", "pb", "e", "x", "px", "d", "z", "pz", "q0", "q4"]
scale = np.array([4, 1/16, 2, 8, 32, 4, 1/32, 1/8, 32, 16, 8, 4])
A = scale[:, None] * s["W"][np.ix_(idx, idx)] / scale[None, :]
bb = scale * s["b"][idx]
for i, name in enumerate(names):
    terms = [(names[j], float(A[i,j])) for j in range(len(idx)) if A[i,j]]
    print(name, "incoming", terms, "bias", bb[i])
print("Normalized supplied initialization:", dict(zip(names, scale*s["h0"][idx])))

# Generic period-L clock:
# u' = relu(u + 1 - L*v)
# v' = relu(u - (L-2) - L*v).
# On its integer cycle, v is the pulse coordinate.
periods = [11*13, 64*11*13, 64*11*13]
T = np.zeros((6, 6), dtype=np.float64)
bias = np.zeros(6, dtype=np.float64)
for j, L in enumerate(periods):
    i = 2*j
    T[i, i] = T[i+1, i] = 1
    T[i, i+1] = T[i+1, i+1] = -L
    bias[i] = 1
    bias[i+1] = -(L-2)
out = np.zeros((4, 6), dtype=np.float64)
out[0, 1] = 5
out[1, 3] = 1
out[2, 5] = 3
out[3, 5] = 1
offset = np.array([2, 0, -2, 0], dtype=np.float64)

# All probe designs are fixed analytically before any EXECUTE results.
probes = [
    ("supplied", 2, 8, 2, 1),
    ("first_counter", 2, 8, 2, 7),
    ("pipeline_P", 3, 9, 7, 7),
    ("pipeline_delay", 4, 10, 7, 7),
]
source_inputs, target_inputs, records = [], [], []
for label, a0, b0, x0, z0 in probes:
    coincidence = int(crt([11, 13], [(10-a0) % 11, (12-b0) % 13])[0])
    event_phase = coincidence + 1
    event_count = 64 - x0 - 8*z0
    final_phase = event_phase + (event_count-1)*143 + 3
    source_phases = [event_phase, final_phase, final_phase+1]
    target_phases = [(p*pow(3, -1, L)) % L
                     for p, L in zip(source_phases, periods)]
    init = np.zeros(6, dtype=np.float64)
    for j, (L, phase) in enumerate(zip(periods, target_phases)):
        init[2*j] = (L-1-phase) % L
        init[2*j+1] = int(init[2*j] == L-1)
    sh = s["h0"].copy()
    sh[10], sh[15], sh[1], sh[13] = a0/4, b0/2, x0/4, z0/32
    th = np.zeros(18, dtype=np.float64)
    th[:6] = init
    source_inputs.append(sh)
    target_inputs.append(th)
    records.append(dict(label=label, source_phases=source_phases,
                        target_phases=target_phases, target_h0=init.tolist()))
    if label == "supplied":
        assert np.array_equal(sh, s["h0"])
        np.savez("/work/answer.npz", W=T, b=bias, V=out, c=offset, h0=init)

np.save("/work/source_probes.npy", np.array(source_inputs))
np.save("/work/target_probes.npy", np.array(target_inputs))
with open("/work/design.json", "w") as f:
    json.dump(dict(periods=periods, probes=records), f, indent=2)
print("Design:", json.dumps(records, indent=2))
print("Saved /work/answer.npz and four predeclared probe initializations.")
