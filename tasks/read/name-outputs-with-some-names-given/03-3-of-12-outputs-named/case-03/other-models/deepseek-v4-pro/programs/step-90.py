# WHY: Create the score matrix S based on our deduced unit-to-breed assignment, saved as /work/answer.npz.
import numpy as np

# Our deduced assignment (unit -> listed breed index)
assignment = {
    0: 9,   # Shiba Inu
    1: 10,  # Siamese
    2: 6,   # Pomeranian
    3: 3,   # Birman
    4: 8,   # Saint Bernard
    5: 1,   # American Pit Bull Terrier
    6: 11,  # Wheaten Terrier
    7: 7,   # Ragdoll
    8: 5,   # Havanese
    9: 4,   # English Setter
    10: 0,  # American Bulldog
    11: 2   # Beagle
}

S = np.zeros((12, 12), dtype=np.float64)
for u, j in assignment.items():
    S[u, j] = 1.0

# Verify it's a permutation matrix
assert np.all(np.sum(S, axis=0) == 1), "Each breed assigned exactly once"
assert np.all(np.sum(S, axis=1) == 1), "Each unit assigned exactly once"

np.savez('/work/answer.npz', S=S)
print("Saved /work/answer.npz")
print("S matrix:\n", S)
