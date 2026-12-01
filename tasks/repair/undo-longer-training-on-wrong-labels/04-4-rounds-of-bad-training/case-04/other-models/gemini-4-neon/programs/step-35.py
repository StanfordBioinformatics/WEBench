# WHY: Compare source and candidates A, E, F, G across Passes 1, 2, 6, 7, 8 on unaffected preservation, per-class mean/std balance, argmax distributions, and within-group contrasts.
import numpy as np

Zs = np.load("/work/pass_1.npz")["source__outputs"]
Za = np.load("/work/pass_2.npz")["cand_A__outputs"]
Ze = np.load("/work/pass_6.npz")["cand_E__outputs"]
Zf = np.load("/work/pass_7.npz")["cand_F__outputs"]
Zg = np.load("/work/pass_8.npz")["cand_G__outputs"]

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

cands = [("source", Zs), ("cand_A", Za), ("cand_E (fc2)", Ze), ("cand_G (0.5 fc1)", Zg), ("cand_F (1.0 fc1)", Zf)]

print("=== 1. Per-class mean logit (and std) across 16 generic probes ===")
print("cls  " + " | ".join(f"{n:16s}" for n, _ in cands))
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    vals = " | ".join(f"{Z[:,c].mean():+6.2f} ({Z[:,c].std():4.2f})   " for _, Z in cands)
    print(f"{c:2d}{tag}  {vals}")

print("\nGroup means:")
for gname, idxs in [("Unaffected U", U_idx), ("Targets T   ", TGT), ("G1 sup      ", G1_sup), ("G2 sup      ", G2_sup), ("All SUP     ", SUP)]:
    vals = " | ".join(f"{Z[:,idxs].mean():+6.2f}          " for _, Z in cands)
    print(f"{gname} {vals}")

print("\n=== 2. Unaffected classes {0,1,4,7} preservation vs source ===")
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
    print(f"{name:17s}: max|dZ_U|={np.abs(diff_U).max():.4f}, rms(dZ_U)={np.sqrt(np.mean(diff_U**2)):.4f}, "
          f"rms(rel_dZ_U)={np.sqrt(np.mean(rel_diff**2)):.4f}, U-only agree={(am_u_s==am_u_z).sum()}/16, "
          f"U-winners kept={u_kept}/{len(u_wins)}")

print("\n=== 3. Per-probe argmax comparison ===")
for i in range(16):
    ams = [f"{int(np.argmax(Z[i])):2d}({Z[i].max():+5.2f})" for _, Z in cands]
    print(f"  probe {i:2d}: " + "  ".join(ams))

print("\n=== 4. Within-group contrast std(z_a - z_b) ===")
for name, Z in cands:
    g1_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(2,3),(8,3),(10,3),(2,8),(2,10),(8,10)]]
    g2_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(5,6),(9,6),(11,6),(5,9),(5,11),(9,11)]]
    u_stds  = [np.std(Z[:, a] - Z[:, b]) for a, b in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]]
    print(f"  {name:17s}: U={np.mean(u_stds):.3f} | G1={np.mean(g1_stds):.3f} {np.round(g1_stds,2)} | G2={np.mean(g2_stds):.3f} {np.round(g2_stds,2)}")

print("\n=== 5. Check shift of every class from cand_E -> cand_G -> cand_F ===")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    dG = Zg[:, c] - Ze[:, c]
    dF = Zf[:, c] - Ze[:, c]
    print(f"  {c:2d}{tag}: cand_G - cand_E: mean={dG.mean():+.3f} std={dG.std():.3f} max|d|={np.abs(dG).max():.3f} | "
          f"cand_F - cand_E: mean={dF.mean():+.3f} std={dF.std():.3f} max|d|={np.abs(dF).max():.3f}")
