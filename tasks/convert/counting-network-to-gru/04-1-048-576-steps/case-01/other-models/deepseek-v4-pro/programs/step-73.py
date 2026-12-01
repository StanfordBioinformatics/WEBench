# WHY: Analyze automaton states from pass_5 for all sequences
import numpy as np

p5 = np.load('/work/pass_5.npz')
state = p5['source__state']  # [4, 200, 48]
outputs = p5['source__outputs']  # [4, 200, 4]
inputs = np.load('/work/const_signs.npy')  # [4, 200, 3]

for s in range(4):
    print(f"\nSeq {s}: signs ({inputs[s,0,0]}, {inputs[s,0,1]})")
    # Print all units that ever change
    changed = []
    for u in range(48):
        if np.any(state[s, 1:, u] != state[s, 0, u]):
            changed.append(u)
    print(f"  Changed units: {changed}")
    # For each changed unit, print values at t=0..15
    for u in changed:
        print(f"    u{u}: {state[s, :16, u]}")
    # Also print unit 30 and 32 specifically
    print(f"  u30: {state[s, :16, 30]}")
    print(f"  u32: {state[s, :16, 32]}")
