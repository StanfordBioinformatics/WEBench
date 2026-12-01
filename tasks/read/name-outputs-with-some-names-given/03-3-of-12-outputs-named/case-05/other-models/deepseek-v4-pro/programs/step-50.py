# WHY: Finalize the unit-to-breed assignment based on all analyses and create the score matrix S.
import numpy as np

# Final mapping (unit -> breed index):
# Group A (cats {0,1,3}): unit 6 -> Abyssinian (0), unit 0 -> Bengal (1), unit 9 -> Maine Coon (3)
# Group B (small dogs {6,10,11}): unit 7 -> Pomeranian (6), unit 8 -> Wheaten (11), unit 1 -> Shiba Inu (10)
# Group C (other dogs {2,7,8}): unit 2 -> Great Pyrenees (2), unit 5 -> Pug (7), unit 3 -> Samoyed (8)
# Group D (other dogs {4,5,9}): unit 11 -> Scottish Terrier (9), unit 4 -> Miniature Pinscher (4), unit 10 -> Newfoundland (5)

unit_to_breed = {
    6: 0,   # Abyssinian
    0: 1,   # Bengal
    9: 3,   # Maine Coon
    7: 6,   # Pomeranian
    8: 11,  # Wheaten Terrier
    1: 10,  # Shiba Inu
    2: 2,   # Great Pyrenees
    5: 7,   # Pug
    3: 8,   # Samoyed
    11: 9,  # Scottish Terrier
    4: 4,   # Miniature Pinscher
    10: 5,  # Newfoundland
}

# Verify all breeds 0-11 are assigned exactly once
assigned_breeds = sorted(unit_to_breed.values())
assert assigned_breeds == list(range(12)), "Breeds missing or duplicated"

# Verify known units
known_units = W['known_units']
assert unit_to_breed[7] == 6, "Known unit 7 mismatch"
assert unit_to_breed[8] == 11, "Known unit 8 mismatch"
assert unit_to_breed[11] == 9, "Known unit 11 mismatch"

# Create score matrix S (12x12) with 1 for the correct assignment, 0 elsewhere.
S = np.zeros((12, 12), dtype=np.float64)
for u, j in unit_to_breed.items():
    S[u, j] = 1.0

# Check that it's a permutation matrix (one 1 per row, one 1 per column)
assert np.all(np.sum(S, axis=1) == 1), "Not one 1 per row"
assert np.all(np.sum(S, axis=0) == 1), "Not one 1 per column"

print("Score matrix S:")
print(S)
print("\nUnit-to-breed mapping:")
for u in range(12):
    j = np.argmax(S[u])
    print(f" Unit {u} -> breed {j}")

# Save
np.savez('/work/answer.npz', S=S)
print("\nSaved answer.npz")
