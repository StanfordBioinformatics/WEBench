# WHY: Analyze relationship between state units and inputs x[2] at various lags using pass_2 data
import numpy as np

# Load pass_2
p2 = np.load('/work/pass_2.npz')
state = p2['source__state']  # [16, 256, 48]
outputs = p2['source__outputs']  # [16, 256, 4]
# Load corresponding inputs
inputs = np.load('/work/inputs_256.npy')  # [16, 256, 3]

print("State shape:", state.shape)
print("Inputs shape:", inputs.shape)

# For each unit, compute the correlation with x[2] at various lags (t, t-1, t-2, ...)
# Since state is ReLU output, it might be zero often.
# We'll look at the first sequence for simplicity.
seq = 0
h = state[seq]  # [256, 48]
x2 = inputs[seq, :, 2]  # [256]

# For a few interesting units, print h vs x2 at same step and lag 1,2
for unit in [0, 2, 3, 9, 10, 13, 18, 27, 32, 34, 37, 38, 44]:
    print(f"\nUnit {unit}:")
    print(" t | x2[t] | h[t] | x2[t-1] | h[t-1]")
    for t in range(1, min(30, 256)):
        print(f" {t:2d} | {x2[t]:7.4f} | {h[t, unit]:8.4f} | {x2[t-1]:7.4f} | {h[t-1, unit]:8.4f}")
