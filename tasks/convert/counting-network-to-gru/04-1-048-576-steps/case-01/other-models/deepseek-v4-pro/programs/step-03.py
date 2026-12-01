# WHY: Load pass_1.npz and inspect source outputs and state
import numpy as np

data = np.load('/work/pass_1.npz')
outputs = data['source__outputs']  # [10, 10, 4]
state = data['source__state']      # [10, 10, 48]

print("outputs shape:", outputs.shape)
print("state shape:", state.shape)

for i in range(10):
    print(f"\nSequence {i}:")
    print("  outputs:")
    print(outputs[i])
    print("  state non-zero units:")
    # print only units that are non-zero at any step
    nonzero_units = np.where(np.any(state[i] != 0, axis=0))[0]
    print(f"  units: {nonzero_units}")
    for t in range(10):
        print(f"    t={t}: state[{nonzero_units}] = {state[i, t, nonzero_units]}")
    print("  outputs diff last step vs first:")
    print(outputs[i, -1] - outputs[i, 0])
