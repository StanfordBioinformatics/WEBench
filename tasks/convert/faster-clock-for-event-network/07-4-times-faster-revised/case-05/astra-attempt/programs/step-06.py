# WHY: Construct additional test initializations analytically, without advancing a network or using measured behavior to choose weights.
import numpy as np
import json

s = np.load("/work/source_weights.npz")
with open("/work/design.json") as f:
    d = json.load(f)
periods = d["periods"]
source_rows, target_rows = [], []

for initial_D in [3, 6]:
    initial_E = 4
    source_state = s["h0"].copy()
    source_state[5] = 16 * initial_D
    source_state[3] = initial_E / 8
    source_rows.append(source_state)

    phase_D = 41 + 1 + (7-initial_D-1)*63
    phase_E = phase_D + 1 + (5-initial_E-1)*441
    source_phases = [41, phase_E, phase_D, phase_E+1]
    target_phases = [
        (phase * pow(4, -1, period)) % period
        for phase, period in zip(source_phases, periods)
    ]
    target_state = np.zeros(16, dtype=np.float64)
    for j, (period, phase) in enumerate(zip(periods, target_phases)):
        target_state[2*j] = period-1-phase
        target_state[2*j+1] = int(phase == 0)
    target_rows.append(target_state)
    print("Fresh source counter initialization:", initial_D, initial_E)
    print("Corresponding target phases:", target_phases)

np.save("/work/source_probe_inputs.npy", np.array(source_rows))
np.save("/work/target_probe_inputs.npy", np.array(target_rows))
