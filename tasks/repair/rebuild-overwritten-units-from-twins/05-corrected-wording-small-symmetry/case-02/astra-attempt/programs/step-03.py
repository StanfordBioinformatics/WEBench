# WHY: Certify the damaged set using exact orbit constraints, then repair only those units.
import numpy as np
import pickle

d = np.load("/work/source_weights.npz")
with open("/work/orbits.pkl", "rb") as f:
    info = pickle.load(f)
records, group = info["records"], info["group"]
w1, b1, w2 = d["W1"], d["b1"], d["W2"][0]
budget = int(d["num_damaged"][0])
capacity = {s: int(np.sum(np.sign(w2) == s)) for s in (-1, 1)}

# Any admissible original must retain at least 35 supplied units.
# Every retained unit forces its entire orbit. Unknown orbits can only
# consume additional capacity, so these are necessary constraints even
# when some original orbits are completely absent from the supplied rows.
feasible = []
for mask in range(1 << len(records)):
    chosen = [k for k in range(len(records)) if mask & (1 << k)]
    retained_upper_bound = sum(len(records[k]["units"]) for k in chosen)
    if retained_upper_bound < len(b1) - budget:
        continue
    used = {
        s: sum(len(records[k]["rows"]) for k in chosen if records[k]["sign"] == s)
        for s in (-1, 1)
    }
    if all(used[s] <= capacity[s] for s in (-1, 1)):
        feasible.append((chosen, retained_upper_bound, used))

print("Structurally feasible orbit selections:", len(feasible))
assert len(feasible) == 1
selected, retained, used = feasible[0]
print("Selected orbits:", selected)
print("Retained-unit upper bound:", retained)
print("Orbit capacities used:", used, "available:", capacity)
assert retained == len(b1) - budget
assert used == capacity

selected_set = set(selected)
damaged = sorted(u for k, rec in enumerate(records)
                 if k not in selected_set for u in rec["units"])
assert len(damaged) == budget
print("Uniquely forced damaged units (zero-based):", damaged)

new_w1, new_b1 = w1.copy(), b1.copy()
assignments = []
for s in (-1, 1):
    slots = [u for u in damaged if np.sign(w2[u]) == s]
    missing = [(k, row, records[k]["bias"])
               for k in selected if records[k]["sign"] == s
               for row in records[k]["missing"]]
    assert len(slots) == len(missing)
    for u, (k, row, bias) in zip(slots, missing):
        # Positive homogeneity makes same-sign slot assignments equivalent.
        new_w1[u] = np.asarray(row, dtype=np.float64) / abs(w2[u])
        new_b1[u] = bias / abs(w2[u])
        assignments.append((u, k, bias))
print("Assignments (unit, target orbit, scale-free bias):", assignments)

# Exact weight-only verification of the task's structural guarantees.
changed = np.flatnonzero(np.any(new_w1 != w1, axis=1) | (new_b1 != b1)).tolist()
assert changed == damaged
assert np.all(np.any(new_w1 != 0, axis=1))
a = np.abs(w2)
r, c = a[:, None]*new_w1, a*new_b1
pairs = {(tuple(r[u]), float(c[u])) for u in range(len(b1))}
assert len(pairs) == len(b1)
signed_pairs = {(int(np.sign(w2[u])), tuple(r[u]), float(c[u]))
                for u in range(len(b1))}
for u in range(len(b1)):
    for p in group:
        assert (int(np.sign(w2[u])), tuple(r[u, list(p)]), float(c[u])) in signed_pairs
assert np.all(np.isfinite(new_w1)) and np.all(np.isfinite(new_b1))
assert max(np.max(np.abs(new_w1)), np.max(np.abs(new_b1))) <= 1e6
assert new_w1.dtype == np.float64 and new_b1.dtype == np.float64

np.savez("/work/answer.npz", W1=new_w1, b1=new_b1)
print("Verified: exactly five forced rows changed; nonzero rows, uniqueness, and complete signed orbits.")
print("Maximum magnitudes:", np.max(np.abs(new_w1)), np.max(np.abs(new_b1)))
print("Saved /work/answer.npz. No network evaluations performed.")
