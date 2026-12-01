# WHY: Create the final score matrix S based on our deduced unit-to-breed mapping.
import numpy as np

# Our deduced mapping:
unit_to_breed = {
    0: 1,   # Bengal
    1: 10,  # Shiba Inu
    2: 2,   # Great Pyrenees
    3: 8,   # Samoyed
    4: 4,   # Miniature Pinscher
    5: 7,   # Pug
    6: 0,   # Abyssinian
    7: 6,   # Pomeranian
    8: 11,  # Wheaten
    9: 3,   # Maine Coon
    10: 5,  # Newfoundland
    11: 9   # Scottish Terrier
}

S = np.zeros((12, 12), dtype=np.float64)
for u, j in unit_to_breed.items():
    S[u, j] = 1.0  # strong positive score

# Ensure the known units match the given ones:
# known_units = [ -1, -1, -1, -1, -1, -1, -1, 6, 11, -1, -1, 9 ]
# So unit 7 -> breed 6, unit 8 -> breed 11, unit 11 -> breed 9.
assert S[7, 6] == 1.0
assert S[8, 11] == 1.0
assert S[11, 9] == 1.0

print("Score matrix S:")
print(S)

np.savez('/work/answer.npz', S=S)
print("Saved answer.npz")
