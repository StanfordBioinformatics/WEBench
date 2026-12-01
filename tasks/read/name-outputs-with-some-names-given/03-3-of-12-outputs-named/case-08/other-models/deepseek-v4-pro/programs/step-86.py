# WHY: Create the final score matrix S based on our deduced unit-to-breed assignment and save it.
import numpy as np

# Assignment mapping unit -> breed
assignment = {
    0: 0,   # Birman
    1: 7,   # Russian Blue
    2: 2,   # Egyptian Mau
    3: 6,   # Ragdoll
    4: 9,   # Siamese
    5: 3,   # German Shorthaired Pointer
    6: 10,  # Staffordshire Bull Terrier
    7: 1,   # British Shorthair
    8: 4,   # Leonberger
    9: 8,   # Shiba Inu
    10: 11, # Wheaten Terrier
    11: 5,  # Pomeranian
}

S = np.zeros((12, 12), dtype=np.float64)
for u, j in assignment.items():
    S[u, j] = 1.0

# Verify known units
known = {0: 0, 3: 6, 5: 3}
for u, j in known.items():
    assert S[u, j] == 1.0, f"Known unit {u} breed {j} not set correctly!"
    print(f"Known unit {u} -> breed {j} OK")

# Verify it's a permutation matrix
assert np.all(np.sum(S, axis=1) == 1), "Each unit must be assigned to exactly one breed"
assert np.all(np.sum(S, axis=0) == 1), "Each breed must be assigned to exactly one unit"

# Ensure no other matching can have same score: we want the Hungarian to pick this unique assignment.
# With S being a permutation matrix, the maximum total score is 12.
# Another permutation could also achieve 12 if there were other 1s, but there aren't.
# So this assignment is the unique maximum.

np.savez('/work/answer.npz', S=S)
print("Saved /work/answer.npz")
print("S matrix:")
print(S)
