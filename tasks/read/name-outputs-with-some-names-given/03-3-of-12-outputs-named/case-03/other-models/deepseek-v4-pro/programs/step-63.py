# WHY: Initialize the best inputs for each unit using the sensitivity inputs and their corresponding logits.
import numpy as np

sens_inputs = np.load('/work/sens_inputs.npy')  # (12, 12288)
pass4_out = np.load('/work/pass_4.npz')['source__outputs']  # (12, 12)
best_x = sens_inputs.copy()
best_logit = np.array([pass4_out[u, u] for u in range(12)])
print("Initial best logits:")
for u in range(12):
    print(f" unit {u}: {best_logit[u]:.4f}")

np.save('/work/best_x.npy', best_x)
np.save('/work/best_logit.npy', best_logit)
