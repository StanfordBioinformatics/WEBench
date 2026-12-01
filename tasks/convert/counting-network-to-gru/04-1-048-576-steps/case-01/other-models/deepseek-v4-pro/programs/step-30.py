# WHY: Load pass_5 (constant sign combos) and analyze state evolution for each sequence
import numpy as np

data = np.load('/work/pass_5.npz')
state = data['source__state']  # [4, 200, 48]
outputs = data['source__outputs']  # [4, 200, 4]

# For each sequence, find the first step where state becomes periodic, and print the period
for s in range(4):
    print(f"\n=== Sequence {s} ===")
    print("Outputs last 10 steps:")
    print(outputs[s, -10:, :])
    # Find units that change over time
    changed_units = []
    for u in range(48):
        if np.any(state[s, 1:, u] != state[s, 0, u]):
            changed_units.append(u)
    print(f"Units that change: {changed_units}")
    # Print the state at t=0,1,2,... until it repeats
    seen = {}
    for t in range(200):
        h = tuple(state[s, t, :])
        if h in seen:
            print(f"State repeats at t={t}, previous at t={seen[h]}")
            break
        seen[h] = t
    else:
        print("No repeat in 200 steps")
    # Print first 20 steps of changing units
    print("First 20 steps of selected units:")
    for t in range(20):
        print(f" t={t}: {state[s, t, changed_units]}")
