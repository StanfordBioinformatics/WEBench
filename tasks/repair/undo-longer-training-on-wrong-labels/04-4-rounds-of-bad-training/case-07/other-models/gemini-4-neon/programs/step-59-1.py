# WHY: Compare EXECUTE outputs of source, C3, C6, C7, C8, C9, C10, C10p, and C11 across probe2 and probe1 (Gate 1 balance, per-breed wins/margins, and Gate 2 U-safety).
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

p2 = {
    "source": load_pass(5),
    "C3":     load_pass(7),
    "C6":     load_pass(8),
    "C7":     load_pass(10),
    "C8":     load_pass(11),
    "C9":     load_pass(13),
    "C10":    load_pass(17),
    "C10p":   load_pass(14),
    "C11":    load_pass(16),
}
p1 = {
    "source": load_pass(1),
    "C3":     load_pass(4),
    "C6":     load_pass(9),
    "C8":     load_pass(12),
    "C10p":   load_pass(15),
}

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]
all_idx = list(range(16))

print("=== PROBE2 summary ===")
for subname, idxs in [("Cat (5)", cat_idx), ("Dog (7)", dog_idx), ("U (4)", u_idx), ("ALL (16)", all_idx)]:
    print(f"\n{subname}:")
    for name, L in p2.items():
        sub = L[idxs]
        sc = sub[:, S_cat].mean(1)
        sd = sub[:, S_dog].mean(1)
        g9 = sub[:, 9] - sc
        g3 = sub[:, 3] - sd
        avg_g = 0.5 * (g9 + g3)
        cd_diff = sub[:, G_cat].mean(1) - sub[:, G_dog].mean(1)
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}±{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}±{g3.std():4.2f} | avg={avg_g.mean():+6.2f} | Gc-Gd={cd_diff.mean():+6.2f}")

print("\n=== PROBE2 per-probe top-3 predictions for source, C8, C10, C10p, C11 ===")
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    parts = []
    for name in ["source", "C8", "C10", "C10p", "C11"]:
        row = p2[name][i]
        top3 = np.argsort(row)[::-1][:3]
        s = ",".join(f"{NAMES[c]}({row[c]:+.1f})" for c in top3)
        parts.append(f"{name}:{s}")
    print(f"  p2[{i:2d}] {grp}: " + " | ".join(parts[:3]))
    print(f"             " + " | ".join(parts[3:]))

print("\n=== PROBE2 delta C10p - C10 (effect of AdamW nonnegativity dW2[S]>=0) ===")
d_p = p2["C10p"] - p2["C10"]
print(f"  Mean logit shift on S: {d_p[:, S_all].mean():+.3f} (min={d_p[:, S_all].min():+.3f}, max={d_p[:, S_all].max():+.3f})")
print(f"  Per S class: " + ", ".join(f"{NAMES[s]}:{d_p[:, s].mean():+.3f}" for s in S_all))

print("\n=== PROBE2 delta C11 - C10p (effect of P_within de-pull on 9 and 3) ===")
d_11 = p2["C11"] - p2["C10p"]
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    top_c10p = NAMES[np.argmax(p2["C10p"][i])]
    print(f"  p2[{i:2d}] {grp} (top={top_c10p:5s}): d9={d_11[i, 9]:+6.3f} (9={p2['C10p'][i,9]:+5.2f}->{p2['C11'][i,9]:+5.2f}) | d3={d_11[i, 3]:+6.3f} (3={p2['C10p'][i,3]:+5.2f}->{p2['C11'][i,3]:+5.2f})")

print("\n=== PROBE1 summary & Gate 2 U-safety ===")
src1 = p1["source"]
u_win_idx = [i for i in range(16) if np.argmax(src1[i]) in U_all]
print(f"Probe1 U-winning indices in source ({len(u_win_idx)}/16): {u_win_idx}")
for name, L in p1.items():
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    # Check U-wins preserved
    kept = 0
    margins = []
    for i in u_win_idx:
        u_best = np.max(L[i, U_all])
        nonu_best = np.max(L[i, S_all + A_all])
        if np.argmax(L[i]) == np.argmax(src1[i]):
            kept += 1
        margins.append(u_best - nonu_best)
    # Also check Probe2 U-winning indices in source
    src2 = p2["source"]
    u2_win = [i for i in range(16) if np.argmax(src2[i]) in U_all]
    kept2 = sum(1 for i in u2_win if np.argmax(p2[name][i]) == np.argmax(src2[i]))
    m2 = [np.max(p2[name][i, U_all]) - np.max(p2[name][i, S_all + A_all]) for i in u2_win]
    print(f"  {name:6s}: p1 9-Sc={g9.mean():+5.2f} 3-Sd={g3.mean():+5.2f} avg={0.5*(g9+g3).mean():+5.2f} | p1 U-kept={kept}/{len(u_win_idx)} minM={min(margins):+5.2f} meanM={np.mean(margins):+5.2f} | p2 U-kept={kept2}/{len(u2_win)} minM={min(m2):+5.2f}")
