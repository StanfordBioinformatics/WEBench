# WHY: Inspect passes 17 and 18 in full, verify all double-dissociation contrasts and the 12x12 canonical audit matrix (including Hungarian matching check), and confirm all 12 unit-to-breed assignments before writing answer.npz.
import numpy as np
from scipy.optimize import linear_sum_assignment

p17 = np.load("/work/pass_17.npz")["source__outputs"]
p18 = np.load("/work/pass_18.npz")["source__outputs"]

labels17 = [
    "P17.00 MC:BrnTaupe(ind)", "P17.01 MC:GryBrn(blkt)", "P17.02 MC:SilvCrm(ind)", "P17.03 MC:BrnCrm(neut)",
    "P17.04 2x2:Gold+FlufMC", "P17.05 2x2:Gold+SpotBen", "P17.06 2x2:Silv+FlufMC", "P17.07 2x2:Silv+SpotBen",
    "P17.08 3way:Abyssinian", "P17.09 3way:Bengal", "P17.10 3way:MaineCoon", "P17.11 PureBenRoset1.8",
    "P17.12 Port:Bengal(nt)", "P17.13 Sit:MinPinBT(nt)", "P17.14 FB:Bengal(neut)", "P17.15 FB:MinPinBT(nt)"
]
breeds = [
    "0:Abyssinian", "1:Bengal", "2:Great_Pyrenees", "3:Maine_Coon",
    "4:Min_Pinscher", "5:Newfoundland", "6:Pomeranian*", "7:Pug",
    "8:Samoyed", "9:Scottish_Terr*", "10:Shiba_Inu", "11:Wheaten_Terr*"
]
labels18 = [f"P18.{j:02d} {breeds[j]}" for j in range(12)] + [
    "P18.12 2x2:Snow+Point", "P18.13 2x2:Grass+Point", "P18.14 2x2:Snow+Flop", "P18.15 2x2:Grass+Flop"
]

anchor = {7: "Pom", 8: "WhT", 11: "Sco"}
hdr = "Stimulus                  " + "".join(f"  u{u:2d}{'*' if u in anchor else ' '}" for u in range(12)) + " | Top 3"

def show_table(title, arr, labels):
    print(f"\n=== {title} ===")
    print(hdr)
    for i, lab in enumerate(labels):
        row = arr[i]
        top3 = np.argsort(-row)[:3]
        tstr = " ".join(f"u{u}({row[u]:+.1f})" for u in top3)
        print(f"{lab:26s}" + "".join(f"{v:+6.1f}" for v in row) + f" | {tstr}")

show_table("PASS 17: MAINE COON vs BENGAL DOUBLE DISSOCIATION & CAT/MINPIN CHECKS", p17, labels17)
show_table("PASS 18: 12-BREED CANONICAL AUDIT & 2x2 GP vs SAMOYED", p18, labels18)

print("\n=== PASS 17 2x2 DOUBLE DISSOCIATION: {Golden, Silver} x {Fluffy MC, Spotted Bengal} ===")
for label, i_mc, i_ben in [("Golden-Brown", 4, 5), ("Silver-Grey ", 6, 7)]:
    d0 = p17[i_ben, 0] - p17[i_mc, 0]
    d9 = p17[i_ben, 9] - p17[i_mc, 9]
    d6 = p17[i_ben, 6] - p17[i_mc, 6]
    print(f"  {label}: MC(u0={p17[i_mc,0]:+.2f}, u9={p17[i_mc,9]:+.2f}) -> Ben(u0={p17[i_ben,0]:+.2f}, u9={p17[i_ben,9]:+.2f}) | shift (u9-u0) = {(p17[i_ben,9]-p17[i_ben,0])-(p17[i_mc,9]-p17[i_mc,0]):+.2f}")

print("\n=== PASS 18 2x2 GREAT PYRENEES (u2) vs SAMOYED (u3): {Snow, Grass} x {Pointed, Floppy} ===")
for idx in range(12, 16):
    print(f"  {labels18[idx]:25s}: u2={p18[idx,2]:+.2f}, u3={p18[idx,3]:+.2f}, (u2-u3)={p18[idx,2]-p18[idx,3]:+.2f}")
ear_snow = (p18[14,2]-p18[14,3]) - (p18[12,2]-p18[12,3])
ear_grass = (p18[15,2]-p18[15,3]) - (p18[13,2]-p18[13,3])
print(f"  Floppy-vs-Pointed shift in (u2-u3): on Snow = {ear_snow:+.2f}, on Grass = {ear_grass:+.2f}, mean = {0.5*(ear_snow+ear_grass):+.2f}")

print("\n=== PASS 18 12x12 CANONICAL AUDIT: HUNGARIAN MATCHING ON RAW LOGITS & SOFTMAX ===")
M_logits = p18[:12, :].T  # shape (12 units, 12 breeds)
# Softmax per canonical stimulus (across the 12 units)
ex = np.exp(p18[:12, :] - p18[:12, :].max(axis=1, keepdims=True))
M_soft = (ex / ex.sum(axis=1, keepdims=True)).T  # (12 units, 12 breeds)

proposed = {
    0: 3,   # Maine Coon
    1: 10,  # Shiba Inu
    2: 2,   # Great Pyrenees
    3: 8,   # Samoyed
    4: 5,   # Newfoundland
    5: 7,   # Pug
    6: 0,   # Abyssinian
    7: 6,   # Pomeranian (GIVEN)
    8: 11,  # Wheaten Terrier (GIVEN)
    9: 1,   # Bengal
    10: 4,  # Miniature Pinscher
    11: 9,  # Scottish Terrier (GIVEN)
}

for name, mat in [("Raw Logits (P18[:12].T)", M_logits), ("Softmax Probs (P18[:12].T)", M_soft)]:
    r_ind, c_ind = linear_sum_assignment(-mat)
    matches = sum(1 for u, j in zip(r_ind, c_ind) if proposed[u] == j)
    print(f"\n  {name}: matches proposed on {matches}/12 units (total={mat[r_ind, c_ind].sum():.3f}):")
    for u, j in zip(r_ind, c_ind):
        ok = "OK" if proposed[u] == j else f"DIFF(prop={breeds[proposed[u]]})"
        print(f"    u{u:2d} -> {breeds[j]:18s} (val={mat[u,j]:+6.3f}) [{ok}]")
