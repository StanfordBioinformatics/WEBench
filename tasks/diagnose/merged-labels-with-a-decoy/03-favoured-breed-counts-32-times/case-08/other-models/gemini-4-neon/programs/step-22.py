# WHY: Verify fc2_w top-5/top-10 positive tails across all 12 breeds and write the verified 12x12 float64 answer matrix M to /work/answer.npz.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

print("=== Final verification: fc2_w positive tails (max, top5, top10, top20, L2+, sum+, mean) ===")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        s = np.sort(fc2_w[c])
        pos = np.maximum(fc2_w[c], 0)
        print(
            f"  {names[c]:14s}: max={s[-1]:+.4f} top5={s[-5:].mean():+.4f} top10={s[-10:].mean():+.4f} "
            f"top20={s[-20:].mean():+.4f} | L2+={np.linalg.norm(pos):.4f} sum+={pos.sum():.3f} mean={fc2_w[c].mean():+.5f} b={fc2_b[c]:+.4f}"
        )

# Build M: M[c, l] = 1.0 if photos of breed c carried label l during fine-tune
M = np.zeros((12, 12), dtype=np.float64)
mapping = {
    # Group A -> 10 (Staffordshire Bull Terrier)
    0: 10, 1: 10, 3: 10, 10: 10,
    # Group B -> 7 (Russian Blue)
    2: 7, 4: 7, 7: 7, 9: 7,
    # Group C -> 11 (Wheaten Terrier)
    5: 11, 6: 11, 8: 11, 11: 11,
}
for c, l in mapping.items():
    M[c, l] = 1.0

assert M.shape == (12, 12) and M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)

np.savez("/work/answer.npz", M=M)
print("\nSaved /work/answer.npz with M:")
print(M.astype(int))
