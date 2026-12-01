# WHY: Print full state for pass_6 seq0 (pulse at t=0) for first 15 steps
import numpy as np

p6 = np.load('/work/pass_6.npz')
state = p6['source__state']  # [8, 200, 48]
outputs = p6['source__outputs']  # [8, 200, 4]

print("Seq0 (pulse at t=0, signs 1,1):")
print("Outputs first 15:")
print(outputs[0, :15, :])
print("\nState non-zero units:")
for t in range(15):
    nz = np.where(state[0, t] != 0)[0]
    vals = state[0, t, nz]
    print(f"t={t}: ", end="")
    for u, v in zip(nz, vals):
        print(f"u{u}:{v:.4f} ", end="")
    print()
