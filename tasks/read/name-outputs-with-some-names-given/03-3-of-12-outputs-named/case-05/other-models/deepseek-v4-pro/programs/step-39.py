# WHY: Use expanded known units to predict remaining breed assignments via linear map.
import numpy as np

fc2_w = W['fc2_w']
known_units = W['known_units']
names_onehot = W['names_onehot']

# Our hypothesized assignments (based on h_sim partition and reasoning)
# We'll try to predict the rest.
assigned_units = [1, 4, 7, 8, 10, 11]
assigned_breeds = [10, 4, 6, 11, 5, 9]  # breed indices

# Get one-hot vectors for these breeds
Y_assigned = np.array([names_onehot[b] for b in assigned_breeds])  # (6,30)
X_assigned = fc2_w[assigned_units]  # (6,128)

# Solve T
T = np.linalg.lstsq(X_assigned, Y_assigned, rcond=None)[0]

# Project all units
proj = fc2_w @ T  # (12,30)

# For each unit, get predicted breed
pred_breeds = []
for u in range(12):
    max_idx = np.argmax(proj[u])
    # find breed j with that one-hot index
    matches = np.where(names_onehot[:, max_idx] == 1)[0]
    if len(matches) > 0:
        breed = matches[0]
    else:
        breed = -1  # not in our breed list
    pred_breeds.append(breed)
    true_breed = int(known_units[u]) if known_units[u] >= 0 else -1
    print(f"Unit {u}: pred breed {breed}, true breed {true_breed}")

# Check consistency: our assigned units should map correctly
print("\nAssigned units check:")
for u, b in zip(assigned_units, assigned_breeds):
    print(f" Unit {u}: assigned {b}, predicted {pred_breeds[u]}")

# Now predict the remaining units: 0,2,3,5,6,9
print("\nPredictions for remaining units:")
for u in [0,2,3,5,6,9]:
    print(f" Unit {u}: predicted breed {pred_breeds[u]}")
