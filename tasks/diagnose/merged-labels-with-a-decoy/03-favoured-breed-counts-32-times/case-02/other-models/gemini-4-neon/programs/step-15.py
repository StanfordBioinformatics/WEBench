# WHY: Analyze all 96 EXECUTE logit vectors (Passes 1-6) and perform baseline-corrected weight-space comparisons of fc2_w and fc1_w across Groups A, B, and C.
import numpy as np

passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 7)]
L_all = np.concatenate(passes, axis=0)  # (96, 12)
L_nat = np.concatenate([passes[0], passes[2], passes[3], passes[4], passes[5]], axis=0)  # (80, 12) excluding linear templates
L_lin = passes[1]  # (16, 12) linear templates

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

print("=== SUMMARY OF 80 GENERAL/SCENE PROBES (PASSES 1, 3, 4, 5, 6) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    sub = L_nat[:, idxs]
    winners = [idxs[w] for w in np.argmax(sub, axis=1)]
    print(f"\nGroup {g} {idxs} (X={X}):")
    for c in idxs:
        z = L_nat[:, c]
        diff = z - L_nat[:, X]
        wc = sum(w == c for w in winners)
        beat_x = int((z > L_nat[:, X]).sum())
        corr_x = np.corrcoef(z, L_nat[:, X])[0, 1]
        print(f"  {c:2d}: win={wc:2d}/80  beatX={beat_x:2d}/80 | mean={z.mean():+6.2f} std={z.std():5.2f} min={z.min():+6.2f} q90={np.percentile(z,90):+6.2f} max={z.max():+6.2f} | "
              f"z-zX: mean={diff.mean():+6.2f} std={diff.std():5.2f} q90={np.percentile(diff,90):+6.2f} max={diff.max():+6.2f} | corr(z,zX)={corr_x:+.3f}")

print("\n=== SUMMARY OF ALL 96 PROBES (INCLUDING PASS 2 LINEAR TEMPLATES) ===")
for g, idxs in groups.items():
    X = standouts[g]
    sub = L_all[:, idxs]
    winners = [idxs[w] for w in np.argmax(sub, axis=1)]
    print(f"\nGroup {g} {idxs} (X={X}):")
    for c in idxs:
        z = L_all[:, c]
        diff = z - L_all[:, X]
        wc = sum(w == c for w in winners)
        beat_x = int((z > L_all[:, X]).sum())
        print(f"  {c:2d}: win={wc:2d}/96  beatX={beat_x:2d}/96 | z-zX: mean={diff.mean():+6.2f} q90={np.percentile(diff,90):+6.2f} max={diff.max():+6.2f} | "
              f"global_win={int((np.argmax(L_all, axis=1)==c).sum()):2d}/96")

# Check Pass 5 (16 breed-targeted synthetic scenes) specifically!
print("\n=== PASS 5 (BREED-TARGETED SCENES) LOGITS BY GROUP ===")
p5_names = [
    "0:AmBulldog", "1:AmPitBull", "2:Boxer", "3:Staffie",
    "4:Bombay1", "5:Bombay2", "6:BritShort", "7:RussBlue", "8:Sphynx",
    "9:GtPyrenees", "10:Havanese1", "11:Havanese2", "12:Samoyed", "13:Wheaten1", "14:Wheaten2", "15:Boxer2"
]
L5 = passes[4]
print(f"{'Scene':14s} | {'A:0':>5s} {'A:1':>5s} {'A:3':>5s} {'A:10':>5s} | {'B:2':>6s} {'B:4':>5s} {'B:7':>5s} {'B:9':>5s} | {'C:5':>5s} {'C:6':>5s} {'C:8':>5s} {'C:11':>5s} | top3")
for i in range(16):
    r = L5[i]
    t3 = np.argsort(r)[-3:][::-1].tolist()
    print(f"{p5_names[i]:14s} | {r[0]:+5.1f} {r[1]:+5.1f} {r[3]:+5.1f} {r[10]:+5.1f} | {r[2]:+6.1f} {r[4]:+5.1f} {r[7]:+5.1f} {r[9]:+5.1f} | {r[5]:+5.1f} {r[6]:+5.1f} {r[8]:+5.1f} {r[11]:+5.1f} | {t3}")

# Check logit correlation matrix across the 80 general probes
print("\n=== LOGIT CORRELATION MATRIX ACROSS 80 GENERAL PROBES (ordered A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
C80 = np.corrcoef(L_nat.T)
print("     " + " ".join(f"{c:6d}" for c in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{C80[i, j]:+6.3f}" for j in order))

# Baseline-corrected fc1_w alignment check!
fc2_w = W["fc2_w"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
argmax_c = np.argmax(fc2_w, axis=0)

print("\n=== BASELINE-CORRECTED FC1_W CHANNEL ALIGNMENT (subtracting row mean of each fc1_w row!) ===")
fc1_c = fc1_w - fc1_w.mean(axis=1, keepdims=True)  # center each hidden unit row across the 128 trunk channels
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    xu = np.where(argmax_c == X)[0]
    xp = fc1_c[xu].mean(axis=0)
    print(f"\nGroup {g}: X={X} (raw fc1_w row mean on X-units = {fc1_w[xu].mean():+.5f})")
    for y in Y:
        yu = np.where(argmax_c == y)[0]
        yp = fc1_c[yu].mean(axis=0)
        oy = np.where(np.isin(argmax_c, [o for o in Y if o != y]))[0]
        oyp = fc1_c[oy].mean(axis=0)
        top20 = np.argsort(yp)[-20:]
        excl20 = np.argsort(yp - oyp)[-20:]
        print(f"  y={y:2d} (n={len(yu):2d}, raw_mn={fc1_w[yu].mean():+.5f}): "
              f"top20 y-ch: y={yp[top20].mean():+.4f}, X={xp[top20].mean():+.4f}, othY={oyp[top20].mean():+.4f} | "
              f"excl20 y-ch: y={yp[excl20].mean():+.4f}, X={xp[excl20].mean():+.4f}")

# Check column-centered fc2_w (subtracting column mean across all 12 classes!) and row-centered fc2_w!
print("\n=== COLUMN-CENTERED FC2_W: z_c[k] = fc2_w[c, k] - mean_all_12(fc2_w[:, k]) ===")
fc2_cc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    print(f"Group {g} {idxs}: " + "  ".join(f"{c:2d}: mean={fc2_cc[c].mean():+.5f} std={fc2_cc[c].std():.4f}" for c in idxs))
