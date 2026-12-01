# WHY: Analyze EXECUTE results descriptively, separating unmodified photographs, pixel-preserving checks, and interpolated crops.
import numpy as np
from scipy.special import softmax

z = np.stack([
    np.concatenate([
        np.load(f"/work/pass_{4*t+b+1}.npz")["source__outputs"]
        for b in range(4)
    ]).reshape(8,8,8)
    for t in range(12)
])
p = softmax(z, axis=-1)
np.save("/work/all_measured_probabilities.npy", p)
means = p.mean(axis=2)
np.set_printoptions(precision=4, suppress=True)
print("Winners by view (rows: original, mirror, 8 shifts, 2 crops):")
print(means.argmax(axis=-1))
print("\nOriginal means:\n", means[0])
print("\nMean across original/mirror/translations:\n", p[:10].mean(axis=(0,2)))
print("\nMean across interpolated crops:\n", p[10:].mean(axis=(0,2)))

rng = np.random.default_rng(202602)
idx = rng.integers(0, 8, size=(200000,8))
for label, per_photo in [
    ("original", p[0]),
    ("original+mirror", p[:2].mean(axis=0)),
    ("original+mirror+translations", p[:10].mean(axis=0))
]:
    freq = np.zeros((8,8))
    for j in range(8):
        bmean = per_photo[j][idx].mean(axis=1)
        freq[j] = np.bincount(bmean.argmax(axis=1), minlength=8)/len(idx)
    print(f"\nWhole-photograph bootstrap winner frequencies, {label}:\n", freq)
    np.save(f"/work/bootstrap_{label.replace('+','_')}.npy", freq)

print("\nMargins on uncertain rows by view:")
for j, a, b in [(0,3,2),(2,2,6),(3,3,1),(5,0,5)]:
    print(f"breed {j}, unit {a} minus unit {b}:", means[:,j,a]-means[:,j,b])

# Direct input comparison only: two Mau photos had nearly identical measured logits.
x = np.asarray(W["photos"])
print("\nPhoto 24 vs 29 input RMS distance:", np.sqrt(np.mean((x[24]-x[29])**2)))
print("Photo 24 vs 29 fraction exactly equal:", np.mean(x[24]==x[29]))
