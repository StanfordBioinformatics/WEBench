# WHY: Summarize measured logits without fitting, keeping repeated views grouped by photograph.
import numpy as np
import json
from scipy.special import softmax

original = np.load("/work/original_probabilities.npy").reshape(64, 8)
by_photo = [[original[i]] for i in range(64)]
with open("/work/view_manifest.json") as f:
    manifest = json.load(f)

view_groups = {"original": {i: original[i] for i in range(64)}}
for pass_id, item in enumerate(manifest, start=5):
    with np.load(f"/work/pass_{pass_id}.npz") as d:
        p = softmax(d["source__outputs"], axis=1)
    group = view_groups.setdefault(item["transform"], {})
    for i, row in zip(item["ids"], p):
        by_photo[i].append(row)
        group[i] = row

averaged = np.array([np.mean(rows, axis=0) for rows in by_photo]).reshape(8, 8, 8)
np.save("/work/view_averaged_probabilities.npy", averaged)
np.set_printoptions(precision=4, suppress=True)
print("Mean probabilities after within-photo view averaging:")
print(averaged.mean(axis=1))
print("Winners:", averaged.mean(axis=1).argmax(axis=1).tolist())

print("\nFixed-view means for uncertain breeds:")
for transform, rows in view_groups.items():
    print(transform)
    for j in [0, 1, 6, 7]:
        ids = np.arange(8*j, 8*j+8)
        if all(int(i) in rows for i in ids):
            mean = np.mean([rows[int(i)] for i in ids], axis=0)
            print(" Breed", j, "winner", mean.argmax(), "mean", mean)

rng = np.random.default_rng(2026)
print("\nPhoto-level bootstrap winner frequencies:")
for j in range(8):
    ix = rng.integers(0, 8, size=(50000, 8))
    means = averaged[j, ix].mean(axis=1)
    freq = np.bincount(means.argmax(axis=1), minlength=8) / len(means)
    print(j, freq)
print("\nRagdoll per-photo view-averaged probabilities:")
print(averaged[6])
