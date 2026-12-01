# WHY: Construct an explicitly uncertain fallback among the 560 lawful sets.
# The digest is only a deterministic tie-breaker; no network behavior is used.
import hashlib
import itertools
import numpy as np

names = [
    "Basset Hound", "Beagle", "Bengal", "Birman", "British Shorthair",
    "Chihuahua", "Egyptian Mau", "Great Pyrenees", "Miniature Pinscher",
    "Pomeranian", "Ragdoll", "Russian Blue", "Samoyed", "Shiba Inu"
]
pairs = [tuple(np.flatnonzero(row)) for row in W["pairs_onehot"]]
lawful = []
for chosen_pairs in itertools.combinations(range(7), 4):
    for members in itertools.product((0, 1), repeat=4):
        lawful.append(tuple(sorted(
            int(pairs[p][m]) for p, m in zip(chosen_pairs, members)
        )))
assert len(lawful) == len(set(lawful)) == 560

digest = hashlib.sha256()
for k in sorted(W):
    if k != "pairs_onehot":
        digest.update(k.encode("ascii"))
        digest.update(np.asarray(W[k], dtype="<f4").tobytes(order="C"))
rank = int.from_bytes(digest.digest(), "big") % len(lawful)
selected = lawful[rank]
s = np.zeros(14, dtype=np.float64)
s[list(selected)] = 1.0
np.savez("/work/answer.npz", s=s)

assert np.isfinite(s).all()
assert sum(s) == 4
assert np.all(np.asarray(W["pairs_onehot"]) @ s <= 1)
print("Fallback rank:", rank, "of", len(lawful))
print("Selected indices:", selected)
print("Selected breeds:", [names[j] for j in selected])
print("s:", s)
