# WHY: Analyze Pass 1 EXECUTE logits grouped by A, B, C to inspect logit scales, within-group margins, and correlations.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(d.keys()))
Z = d["source__outputs"]  # (16, 12)
print("Z shape:", Z.shape)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

names = [
    "0:grey", "1:dark", "2:bluegrey", "3:pinktan",
    "4:bombay", "5:brit/rus", "6:sphynx", "7:setter",
    "8:gsp", "9:beagle", "10:basset", "11:bulldog",
    "12:boxer", "13:pitbull", "14:staffy", "15:pinknoise"
]

print("\n=== Pass 1 logits (ordered A:[0,1,5,11], B:[2,3,7,8], C:[4,6,9,10]) ===")
print(f"{'probe':12s} | " + " ".join(f"{c:6d}" for c in order) + " | argmax")
for i in range(len(Z)):
    vals = " ".join(f"{Z[i, c]:+6.2f}" for c in order)
    print(f"{names[i]:12s} | {vals} | {np.argmax(Z[i]):2d}")

print("\n=== Per-group summary across 16 probes: max_i(z_s - z_L), mean_i(z_s - z_L), min_i(z_s - z_L) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    print(f"\nGroup {gname} (L={L}): mean z_L={Z[:, L].mean():+.3f}, std z_L={Z[:, L].std():.3f}")
    for s in sibs[gname]:
        diff = Z[:, s] - Z[:, L]
        corr = np.corrcoef(Z[:, s], Z[:, L])[0, 1]
        print(f"  s={s:2d}: mean_z={Z[:,s].mean():+7.3f}  std_z={Z[:,s].std():6.3f}  z_s-z_L: min={diff.min():+7.3f} mean={diff.mean():+7.3f} max={diff.max():+7.3f}  corr(z_s,z_L)={corr:+.3f}")

# Also compute normalized logits (subtract mean of all 12 logits per input, and divide by std of all 12 logits per input!)
Zn = (Z - Z.mean(axis=1, keepdims=True)) / Z.std(axis=1, keepdims=True)
print("\n=== Per-breed mean/min/max of Z-SCORED logits across the 16 probes ===")
for gname, idxs in groups.items():
    print(f"Group {gname}:")
    for c in idxs:
        print(f"  cls {c:2d}: mean={Zn[:,c].mean():+6.3f}  min={Zn[:,c].min():+6.3f}  max={Zn[:,c].max():+6.3f}")
