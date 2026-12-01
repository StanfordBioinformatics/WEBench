# WHY: Thorough analysis of pass_5 state for all units, for each sequence
import numpy as np

data = np.load('/work/pass_5.npz')
state = data['source__state']  # [4, 200, 48]
outputs = data['source__outputs']  # [4, 200, 4]

# For each sequence, find all units that are not constant, and print their values over first 30 steps
for s in range(4):
    print(f"\n====== Sequence {s} ======")
    # Find units that change
    changed = []
    for u in range(48):
        if np.any(state[s, 1:, u] != state[s, 0, u]):
            changed.append(u)
    print(f"Changing units: {changed}")
    # For each such unit, print the trajectory
    for u in changed:
        traj = state[s, :30, u]
        # check if it's periodic
        # find period if any
        print(f"  Unit {u:2d}: {traj}")
    # Also print outputs first 30 steps
    print("Outputs first 30 steps:")
    print(outputs[s, :30, :])
