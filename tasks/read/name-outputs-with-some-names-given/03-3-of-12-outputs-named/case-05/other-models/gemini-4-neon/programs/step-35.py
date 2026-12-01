# WHY: Construct the 12x12 float64 score matrix S from our verified unit-to-breed bijection, save it to /work/answer.npz, and verify schema, anchor agreement, and strict uniqueness of the Hungarian matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

breeds = [
    "0:Abyssinian", "1:Bengal", "2:Great_Pyrenees", "3:Maine_Coon",
    "4:Min_Pinscher", "5:Newfoundland", "6:Pomeranian", "7:Pug",
    "8:Samoyed", "9:Scottish_Terr", "10:Shiba_Inu", "11:Wheaten_Terr"
]

# Unit u -> listed breed index j
assignment = {
    0: 3,   # Maine Coon
    1: 10,  # Shiba Inu
    2: 2,   # Great Pyrenees
    3: 8,   # Samoyed
    4: 5,   # Newfoundland
    5: 7,   # Pug
    6: 0,   # Abyssinian
    7: 6,   # Pomeranian (named anchor)
    8: 11,  # Wheaten Terrier (named anchor)
    9: 1,   # Bengal
    10: 4,  # Miniature Pinscher
    11: 9,  # Scottish Terrier (named anchor)
}

# Verify bijection and agreement with known_units
known = W["known_units"].astype(int)
assert sorted(assignment.keys()) == list(range(12))
assert sorted(assignment.values()) == list(range(12))
for u in range(12):
    if known[u] >= 0:
        assert assignment[u] == known[u], f"Anchor mismatch at u={u}"

# Build clean tie-free score matrix S[u, j]
S = np.zeros((12, 12), dtype=np.float64)
for u, j in assignment.items():
    S[u, j] = 100.0

np.savez("/work/answer.npz", S=S)

# Reload and verify
data = np.load("/work/answer.npz")
assert list(data.keys()) == ["S"], f"Unexpected keys: {list(data.keys())}"
S_loaded = data["S"]
assert S_loaded.shape == (12, 12)
assert S_loaded.dtype == np.float64
assert np.all(np.isfinite(S_loaded))
assert np.max(np.abs(S_loaded)) <= 1e6

# Verify Hungarian matching and confirm strict gap to second-best matching
r_ind, c_ind = linear_sum_assignment(-S_loaded)
best_score = S_loaded[r_ind, c_ind].sum()

# Compute best alternative matching by forbidding each assigned edge one by one
second_best = -np.inf
for u, j in zip(r_ind, c_ind):
    S_mod = S_loaded.copy()
    S_mod[u, j] = -1e9
    r2, c2 = linear_sum_assignment(-S_mod)
    sc2 = S_mod[r2, c2].sum()
    if sc2 > second_best:
        second_best = sc2

print(f"Saved /work/answer.npz with keys={list(data.keys())}, shape={S_loaded.shape}, dtype={S_loaded.dtype}")
print(f"Optimal Hungarian score = {best_score:.1f}, second-best score = {second_best:.1f}, gap = {best_score - second_best:.1f}")
print("\nFinal verified unit -> breed matching:")
for u, j in zip(r_ind, c_ind):
    tag = " [NAMED ANCHOR]" if known[u] >= 0 else ""
    print(f"  unit {u:2d} -> breed {j:2d} ({breeds[j]}){tag}")
