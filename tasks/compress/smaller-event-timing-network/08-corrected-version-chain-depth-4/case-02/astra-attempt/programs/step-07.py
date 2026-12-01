# WHY: Construct validation inputs by changing counter residuals and applying
# the same symbolic phase transformation. No transitions or activations are
# computed, and the submitted network is not modified.
import numpy as np
import json

z = np.load("/work/normalized_source.npz")
candidate = np.load("/work/answer.npz")
names = list(z["names"])
idx = {name:i for i,name in enumerate(names)}
with open("/work/symbolic_schedules.json") as f:
    schedules = json.load(f)
gate_period, gate_phase = schedules["gate"]

source_rows = []
target_rows = []
for residual5 in (4,3,2):
    start = z["h0"].copy()
    start[idx["count5b"]] = residual5
    start[idx["count6a"]] = 5
    start[idx["count6b"]] = 5
    source_rows.append(start / z["scale"])

    # Symbolic divider and delay composition for these residual parameters.
    phase5b = gate_phase + 1 + (5-residual5-1)*gate_period
    phase_readout3 = phase5b + 1
    phase6a = phase_readout3 + 1 + (6-5-1)*1575
    phase_readout0 = phase6a + 1 + (6-5-1)*9450
    start_target = candidate["h0"].copy()
    start_target[0] = 56700-1-phase_readout0
    start_target[6] = 1575-1-phase_readout3
    target_rows.append(np.pad(start_target, (0,15)))

np.save("/work/probe_source_initials.npy",
        np.array(source_rows, dtype=np.float64))
np.save("/work/probe_target_initials.npy",
        np.array(target_rows, dtype=np.float64))
print("Prepared three initial-state pairs; candidate weights unchanged.")
