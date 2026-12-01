# WHY: Load pass_6 and analyze state to trace x[2] pulse through delay line
import numpy as np

p6 = np.load('/work/pass_6.npz')
state = p6['source__state']  # [8, 200, 48]
outputs = p6['source__outputs']  # [8, 200, 4]
inputs = np.load('/work/probe_delay_pulse.npy')  # [8, 200, 3]

print("Inputs: each seq has a pulse at different t")
for s in range(8):
    t_pulse = np.where(inputs[s, :, 2] != 0)[0][0]
    print(f"Seq {s}: pulse at t={t_pulse}")
    # For this seq, print state at a few steps around pulse for units that show the pulse
    # Let's find units that change value after the pulse
    # First, get baseline (t=0)
    baseline = state[s, 0]
    for t in range(200):
        diff = state[s, t] - baseline
        if np.any(diff != 0):
            changed_units = np.where(diff != 0)[0]
            print(f"  t={t}: changed units: {list(changed_units)} values: {state[s, t, changed_units]}")
    print()
    break  # just first sequence for now
