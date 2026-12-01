# WHY: Comprehensive side-by-side comparison of source, C10p, C11, C12, and C12m across all 48 probes (probe1, probe2, probe3) on Gate 1 balance, breed-level accuracy/diversity, and Gate 2 U-safety.
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]
P3_LBL = ['U:Bombay', 'U:BritShort', 'U:RussBlue', 'U:Sphynx', 'C:Siamese1', 'C:Siamese2', 'C:Birman', 'C:Ragdoll', 'C:Persian1', 'C:Persian2', 'D:GP1_grass', 'D:GP2_field', 'D:Samoyed1', 'D:Samoyed2', 'D:Wheaten', 'D:Havanese']

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

p1 = {"source": load_pass(1), "C10p": load_pass(15), "C11": load_pass(18), "C12": load_pass(25)}
p2 = {"source": load_pass(5), "C10p": load_pass(14), "C11": load_pass(16), "C12": load_pass(19), "C12m": load_pass(20)}
p3 = {"source": load_pass(21), "C10p": load_pass(22), "C12": load_pass(23), "C12m": load_pass(24)}

def summarize(title, data, idxs=None):
    print(f"\n=== {title} ===")
    src = data["source"]
    if idxs is None:
        idxs = list(range(len(src)))
    u_src_win = [i for i in idxs if np.argmax(src[i]) in U_all]
    for name, L in data.items():
        sub = L[idxs]
        g9 = sub[:, 9] - sub[:, S_cat].mean(1)
        g3 = sub[:, 3] - sub[:, S_dog].mean(1)
        avg = 0.5 * (g9 + g3)
        cd = sub[:, G_cat].mean(1) - sub[:, G_dog].mean(1)
        # U safety on source-U winners
        if u_src_win:
            kept = sum(1 for i in u_src_win if np.argmax(L[i]) == np.argmax(src[i]))
            ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_src_win]
            u_str = f"Ukept={kept}/{len(u_src_win)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f}"
        else:
            u_str = ""
        # Count total winners in S, A, U
        preds = np.argmax(sub, axis=1)
        nS = sum(p in S_all for p in preds)
        nA = sum(p in A_all for p in preds)
        nU = sum(p in U_all for p in preds)
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Gc-Gd={cd.mean():+5.2f} | wins(S/A/U)={nS:2d}/{nA:2d}/{nU:2d} | {u_str}")

summarize("PROBE1 (16: colors/textures)", p1)
summarize("PROBE2 ALL (16)", p2)
summarize("PROBE2 Cat (5)", p2, [0, 1, 2, 3, 13])
summarize("PROBE2 Dog (7)", p2, [4, 5, 6, 7, 12, 14, 15])
summarize("PROBE2 U (4)", p2, [8, 9, 10, 11])
summarize("PROBE3 ALL (16: all 12 breeds)", p3)

# Aggregate ALL 48 probes (probe1 + probe2 + probe3) for source, C10p, C12!
print("\n=== GRAND TOTAL ACROSS ALL 48 PROBES (probe1 + probe2 + probe3) ===")
for name in ["source", "C10p", "C12"]:
    L = np.vstack([p1[name], p2[name], p3[name]])
    Lsrc = np.vstack([p1["source"], p2["source"], p3["source"]])
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    avg = 0.5 * (g9 + g3)
    u_src = [i for i in range(48) if np.argmax(Lsrc[i]) in U_all]
    kept = sum(1 for i in u_src if np.argmax(L[i]) == np.argmax(Lsrc[i]))
    ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_src]
    preds = np.argmax(L, axis=1)
    counts = {NAMES[c]: int(np.sum(preds == c)) for c in range(12)}
    nz = sum(v > 0 for v in counts.values())
    print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Ukept={kept}/{len(u_src)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f} | active_breeds={nz}/12")
    print(f"    breed wins: " + " ".join(f"{k}:{v}" for k, v in counts.items() if v > 0))

# Detailed Probe3 per-image predictions for source, C10p, C12, C12m
print("\n=== PROBE3 per-image top-3 predictions ===")
for i in range(16):
    parts = []
    for name in ["source", "C10p", "C12", "C12m"]:
        row = p3[name][i]
        top3 = np.argsort(row)[::-1][:3]
        s = ",".join(f"{NAMES[c]}({row[c]:+.1f})" for c in top3)
        parts.append(f"{name}:{s}")
    print(f"  p3[{i:2d}] {P3_LBL[i]:11s} | {parts[0]} | {parts[1]}")
    print(f"                     | {parts[2]} | {parts[3]}")
