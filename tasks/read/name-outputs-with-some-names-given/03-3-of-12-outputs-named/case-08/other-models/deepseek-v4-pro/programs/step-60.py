# WHY: Create the score matrix S based on our deduced unit-to-breed assignment.
import numpy as np

# Deduced assignment: unit -> breed
# Group A (colorpoint cats): 0->0 (Birman), 3->6 (Ragdoll), 4->9 (Siamese)
# Group B (solid/spotted cats): 1->1 (British Shorthair), 2->7 (Russian Blue), 7->2 (Egyptian Mau)
# Group D (large dogs): 5->3 (GSP), 6->10 (Staffordshire Bull Terrier), 8->4 (Leonberger)
# Group C (small/medium dogs): 9->5 (Pomeranian), 10->8 (Shiba Inu), 11->11 (Wheaten Terrier)
assignment = [
    (0, 0),
    (1, 1),
    (2, 7),
    (3, 6),
    (4, 9),
    (5, 3),
    (6, 10),
    (7, 2),
    (8, 4),
    (9, 5),
    (10, 8),
    (11, 11)
]

# Create S matrix: S[u, j] = 1 if unit u corresponds to breed j, else 0.
S = np.zeros((12, 12), dtype=np.float64)
for u, j in assignment:
    S[u, j] = 1.0

# Ensure known units are correct
known = {0:0, 3:6, 5:3}
for u, j in known.items():
    assert S[u, j] == 1.0, f"Known unit {u} breed {j} not set correctly!"

# Verify each row and column has exactly one 1 (a permutation matrix)
assert np.all(np.sum(S, axis=1) == 1), "Each unit must be assigned to exactly one breed"
assert np.all(np.sum(S, axis=0) == 1), "Each breed must be assigned to exactly one unit"

# Save
np.savez('/work/answer.npz', S=S)
print("Saved /work/answer.npz")
print("S matrix:")
print(S)
