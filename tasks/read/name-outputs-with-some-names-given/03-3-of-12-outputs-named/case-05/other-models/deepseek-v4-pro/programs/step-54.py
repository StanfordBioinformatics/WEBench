# WHY: Double-check the submitted S matrix and reasoning.
import numpy as np

S = np.load('/work/answer.npz')['S']
print("Current S matrix:")
print(S)
print("\nUnit-to-breed mapping (from S):")
for u in range(12):
    breed = np.argmax(S[u])
    known = W['known_units'][u]
    print(f" Unit {u}: breed {breed} (known: {int(known) if known>=0 else '?'})")

# Verify known constraints
assert S[7,6] == 1, "Unit 7 should be breed 6"
assert S[8,11] == 1, "Unit 8 should be breed 11"
assert S[11,9] == 1, "Unit 11 should be breed 9"
print("\nKnown unit constraints satisfied.")
