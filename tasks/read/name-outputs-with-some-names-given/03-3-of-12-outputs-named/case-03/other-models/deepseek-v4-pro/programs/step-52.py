# WHY: Create inputs based on linearized sensitivity for each unit, to probe unit behavior.
import numpy as np

sens = np.load('/work/sensitivities.npy')  # (12, 12288)
print("Sensitivity stats: min={:.4f}, max={:.4f}".format(np.min(sens), np.max(sens)))

# For each unit, create input = sensitivity / max_abs * scale. We'll try scale=1.0 (so max absolute value = 1)
inputs = []
for u in range(12):
    s = sens[u]
    max_abs = np.max(np.abs(s))
    if max_abs > 0:
        x = s / max_abs  # scale so max absolute value = 1
    else:
        x = s
    inputs.append(x)
inputs = np.array(inputs)
print("Inputs shape:", inputs.shape)
np.save('/work/sens_inputs.npy', inputs)
