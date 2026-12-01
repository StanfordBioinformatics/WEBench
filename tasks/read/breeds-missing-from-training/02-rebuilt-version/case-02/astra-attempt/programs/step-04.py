# WHY: Create a finite float64 score vector using a reproducible, explicitly uncertain lawful guess.
import numpy as np
import hashlib
import itertools

D = np.load("/work/weight_copy.npz")
pairs = [np.flatnonzero(row).tolist() for row in D["pairs_onehot"]]
lawful = []
for chosen_pairs in itertools.combinations(range(7), 4):
    for choices in itertools.product((0, 1), repeat=4):
        lawful.append(tuple(sorted(pairs[p][c] for p, c in zip(chosen_pairs, choices))))
assert len(lawful) == len(set(lawful)) == 560

h = hashlib.sha256()
for name in sorted(k for k in D.files if k != "pairs_onehot"):
    h.update(name.encode())
    h.update(np.asarray(D[name], dtype="<f8").tobytes())
selected = lawful[int.from_bytes(h.digest(), "big") % len(lawful)]

s = np.full(14, 2/7, dtype=np.float64)
s[list(selected)] += 1e-6
np.savez("/work/answer.npz", s=s)

names = [
    "Basset Hound", "Beagle", "Bengal", "Birman", "British Shorthair",
    "Chihuahua", "Egyptian Mau", "Great Pyrenees", "Miniature Pinscher",
    "Pomeranian", "Ragdoll", "Russian Blue", "Samoyed", "Shiba Inu"
]
print("Low-confidence guess:", [(j, names[j]) for j in selected])
print("Scores:", s)
print("Lawful:", all(sum(j in selected for j in pair) <= 1 for pair in pairs))
