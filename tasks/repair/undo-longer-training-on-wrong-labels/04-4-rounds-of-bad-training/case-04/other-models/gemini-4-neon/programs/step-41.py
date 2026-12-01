# WHY: Compare all refined candidates (E, G, F vs H, J, I) against source across the 16 diagnostic probes to evaluate unaffected-class stability, group balance, and within-group contrast restoration.
import numpy as np

Zs = np.load("/work/pass_1.npz")["source__outputs"]
Ze = np.load("/work/pass_6.npz")["cand_E__outputs"]
Zf = np.load("/work/pass_7.npz")["cand_F__outputs"]
Zg = np.load("/work/pass_8.npz")["cand_G__outputs"]
Zh = np.load("/work/pass_9.npz")["cand_H__outputs"]
Zi = np.load("/work/pass_10.npz")["cand_I__outputs"]
Zj = np.load("/work/pass_11.npz")["cand_J__outputs"]

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

cands = [
    ("source", Zs),
    ("E(emp,fc2)", Ze),
    ("G(emp,.5f1)", Zg),
    ("F(emp,1f1)", Zf),
    ("H(bal,fc2)", Zh),
    ("J(bal,.6f1)", Zj),
    ("I(bal,1f1)", Zi),
]

print("=== 1. Per-class mean logit (std) ===")
print("cls  " + " | ".join(f"{n:13s}" for n, _ in cands))
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    vals = " | ".join(f"{Z[:,c].mean():+5.2f} ({Z[:,c].std():4.2f}) " for _, Z in cands)
    print(f"{c:2d}{tag}  {vals}")

print("\nGroup means:")
for gname, idxs in [("Unaffected U", U_idx), ("Targets T   ", TGT), ("G1 sup      ", G1_sup), ("G2 sup      ", G2_sup), ("All SUP     ", SUP), ("G1 all(4)   ", [2,3,8,10]), ("G2 all(4)   ", [5,6,9,11])]:
    vals = " | ".join(f"{Z[:,idxs].mean():+6.2f}       " for _, Z in cands)
    print(f"{gname} {vals}")

print("\n=== 2. Unaffected {0,1,4,7} preservation vs source ===")
for name, Z in cands[1:]:
    diff_U = Z[:, U_idx] - Zs[:, U_idx]
    rel_s = Zs[:, U_idx] - Zs[:, U_idx].mean(axis=1, keepdims=True)
    rel_z = Z[:, U_idx] - Z[:, U_idx].mean(axis=1, keepdims=True)
    rel_diff = rel_z - rel_s
    am_u_s = np.argmax(Zs[:, U_idx], axis=1)
    am_u_z = np.argmax(Z[:, U_idx], axis=1)
    am_s = np.argmax(Zs, axis=1)
    am_z = np.argmax(Z, axis=1)
    u_wins = [i for i in range(16) if am_s[i] in U_idx]
    u_kept = sum(am_z[i] == am_s[i] for i in u_wins)
    # Also check rms on the 6 unaffected-winning probes specifically!
    rms_uwin = np.sqrt(np.mean((Z[u_wins][:, U_idx] - Zs[u_wins][:, U_idx])**2))
    print(f"{name:13s}: max|dZ_U|={np.abs(diff_U).max():.4f}, rms(dZ_U)={np.sqrt(np.mean(diff_U**2)):.4f}, "
          f"rms(U-win probes)={rms_uwin:.4f}, U-only agree={(am_u_s==am_u_z).sum():2d}/16, U-winners kept={u_kept}/{len(u_wins)}")

print("\n=== 3. Argmax counts ===")
for name, Z in cands:
    am = np.argmax(Z, axis=1)
    counts = {c: int((am == c).sum()) for c in range(12) if (am == c).sum() > 0}
    print(f"  {name:13s}: {counts}")

print("\n=== 4. Within-group contrast std(z_a - z_b) ===")
for name, Z in cands:
    g1_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(2,3),(8,3),(10,3),(2,8),(2,10),(8,10)]]
    g2_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(5,6),(9,6),(11,6),(5,9),(5,11),(9,11)]]
    u_stds  = [np.std(Z[:, a] - Z[:, b]) for a, b in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]]
    print(f"  {name:13s}: U={np.mean(u_stds):.3f} | G1={np.mean(g1_stds):.3f} {np.round(g1_stds,2)} | G2={np.mean(g2_stds):.3f} {np.round(g2_stds,2)}")

print("\n=== 5. Check shift of cand_J and cand_I relative to cand_H ===")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    dJ = Zj[:, c] - Zh[:, c]
    dI = Zi[:, c] - Zh[:, c]
    print(f"  {c:2d}{tag}: J-H mean={dJ.mean():+.3f} std={dJ.std():.3f} | I-H mean={dI.mean():+.3f} std={dI.std():.3f}")
