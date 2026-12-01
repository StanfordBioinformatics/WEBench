# WHY: Generate scaled sensitivity inputs for each unit to find the scale that maximizes each unit's logit.
import numpy as np

sens = np.load('/work/sensitivities.npy')  # (12, 12288)
scales = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]

inputs = []
for u in range(12):
    for s in scales:
        x = sens[u] * s
        # Clip to [-2, 2] to stay in valid pixel range? Not strictly required but good.
        x = np.clip(x, -2, 2)
        inputs.append(x)
inputs = np.array(inputs)
print("Generated", inputs.shape[0], "inputs")
np.save('/work/scaled_sens_inputs.npy', inputs)
