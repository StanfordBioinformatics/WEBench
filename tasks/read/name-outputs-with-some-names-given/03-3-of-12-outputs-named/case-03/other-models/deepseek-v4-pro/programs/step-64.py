# WHY: Compute the current best prototype for each unit by finding which unit's prototype maximizes its logit.
import numpy as np

L = np.load('/work/pass_4.npz')['source__outputs']  # (12,12)
sens = np.load('/work/sens_inputs.npy')  # (12, 12288)

# For each unit v (column), find the prototype u that maximizes L[u,v]
best_proto_idx = np.argmax(L, axis=0)  # (12,) index of prototype
print("Best prototype index for each unit:")
for v in range(12):
    print(f" unit {v}: best prototype is unit {best_proto_idx[v]} with logit {L[best_proto_idx[v], v]:.4f}")

# Create new prototypes by assigning to each unit the sensitivity input of its best prototype
new_best_x = sens[best_proto_idx]  # (12, 12288)
print("\nNew prototypes shape:", new_best_x.shape)

# Save for evaluation
np.save('/work/best_x_iter1.npy', new_best_x)
