# WHY: Deep analysis of source state and logic from pass_5 (constant signs)
import numpy as np

data = np.load('/work/pass_5.npz')
state = data['source__state']  # [4, 200, 48]
outputs = data['source__outputs']  # [4, 200, 48]? actually [4,200,4]

# Load inputs for these sequences
inputs = np.load('/work/const_signs.npy')  # [4, 200, 3]

print("Input signs:")
for s in range(4):
    print(f" Seq {s}: x0={inputs[s,0,0]}, x1={inputs[s,0,1]}")

# For each sequence, print state at t=0..15 for all units that are not always zero
# Also print outputs
for s in range(4):
    print(f"\n====== Seq {s} ======")
    print("t | outputs (0 1 2 3) | non-zero units state")
    for t in range(16):
        out = outputs[s, t]
        # get indices where state != 0
        nz = np.where(state[s, t] != 0)[0]
        state_str = " ".join([f"u{u}:{state[s,t,u]:.4f}" for u in nz])
        print(f"{t:2d} | {out[0]:.4f} {out[1]:.4f} {out[2]:.4f} {out[3]:.4f} | {state_str}")
