# WHY: Compare source, C10p, C12, and C12m across all 48 probes (probe1+probe2+probe3) and verify all weight-space properties to select the final candidate for /work/answer.npz.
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

sets = {
    "probe1": {"source": load_pass(1),  "C10p": load_pass(15), "C12": load_pass(25), "C12m": load_pass(26)},
    "probe2": {"source": load_pass(5),  "C10p": load_pass(14), "C12": load_pass(19), "C12m": load_pass(20)},
    "probe3": {"source": load_pass(21), "C10p": load_pass(22), "C12": load_pass(23), "C12m": load_pass(24)},
}

for sname, data in sets.items():
    print(f"\n=== {sname} (16) ===")
    src = data["source"]
    u_win = [i for i in range(16) if np.argmax(src[i]) in U_all]
    for name in ["source", "C10p", "C12", "C12m"]:
        L = data[name]
        g9 = L[:, 9] - L[:, S_cat].mean(1)
        g3 = L[:, 3] - L[:, S_dog].mean(1)
        avg = 0.5 * (g9 + g3)
        cd = L[:, G_cat].mean(1) - L[:, G_dog].mean(1)
        kept = sum(1 for i in u_win if np.argmax(L[i]) == np.argmax(src[i]))
        ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_win]
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Gc-Gd={cd.mean():+5.2f} | Ukept={kept}/{len(u_win)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f}")

print("\n=== ALL 48 PROBES COMBINED ===")
Lsrc = np.vstack([sets[s]["source"] for s in ["probe1", "probe2", "probe3"]])
u_win_all = [i for i in range(48) if np.argmax(Lsrc[i]) in U_all]
for name in ["source", "C10p", "C12", "C12m"]:
    L = np.vstack([sets[s][name] for s in ["probe1", "probe2", "probe3"]])
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    avg = 0.5 * (g9 + g3)
    cd = L[:, G_cat].mean(1) - L[:, G_dog].mean(1)
    kept = sum(1 for i in u_win_all if np.argmax(L[i]) == np.argmax(Lsrc[i]))
    ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_win_all]
    preds = np.argmax(L, axis=1)
    u_tot = sum(p in U_all for p in preds)
    s_tot = sum(p in S_all for p in preds)
    a_tot = sum(p in A_all for p in preds)
    nz = len(set(preds.tolist()))
    print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Gc-Gd={cd.mean():+5.2f} | Ukept={kept}/{len(u_win_all)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f} | wins(S/A/U)={s_tot:2d}/{a_tot:2d}/{u_tot:2d} | breeds={nz}/12")

# Inspect every single one of the 16 source-U-winning probes across all 48!
print("\n=== All 16 source-U-winning probes: margins (U_best - nonU_best) across source, C10p, C12, C12m ===")
probe_tags = [f"p1[{i:2d}]" for i in range(16)] + [f"p2[{i:2d}]" for i in range(16)] + [f"p3[{i:2d}]" for i in range(16)]
Ls = {n: np.vstack([sets[s][n] for s in ["probe1", "probe2", "probe3"]]) for n in ["source", "C10p", "C12", "C12m"]}
for i in u_win_all:
    u_cls = NAMES[np.argmax(Lsrc[i])]
    vals = []
    for n in ["source", "C10p", "C12", "C12m"]:
        m = np.max(Ls[n][i, U_all]) - np.max(Ls[n][i, S_all + A_all])
        ru = NAMES[np.argmax(Ls[n][i, S_all + A_all]) if False else (S_all + A_all)[np.argmax(Ls[n][i, S_all + A_all])]]
        vals.append(f"{n}:{m:+5.2f}({ru})")
    print(f"  {probe_tags[i]} win={u_cls:4s} | " + " | ".join(vals))

# Also check per-breed mean logits across all 48 probes (is any suppressed breed under- or over-shifted relative to its siblings?)
print("\n=== Per-breed mean logits across all 48 probes (within-group balance!) ===")
for n in ["source", "C10p", "C12", "C12m"]:
    L = Ls[n]
    m = L.mean(0)
    gc_str = " ".join(f"{NAMES[c]}:{m[c]:+5.2f}" for c in G_cat)
    gd_str = " ".join(f"{NAMES[c]}:{m[c]:+5.2f}" for c in G_dog)
    u_str  = " ".join(f"{NAMES[c]}:{m[c]:+5.2f}" for c in U_all)
    print(f"  {n:6s} | G_cat: {gc_str} | G_dog: {gd_str} | U: {u_str}")
