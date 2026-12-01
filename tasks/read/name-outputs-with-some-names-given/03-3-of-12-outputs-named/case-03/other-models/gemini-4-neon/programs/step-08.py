# WHY: Detailed analysis of Pass 2 EXECUTE logits (raw, z-scored, double-centered, and correlation across units)
import numpy as np

p2 = np.load("/work/pass_2.npz")["source__outputs"]  # (16, 12)
p1 = np.load("/work/pass_1.npz")["source__outputs"]  # (16, 12)
known = W['known_units'].astype(int)
short = ["AmBull", "PitBul", "Beagle", "Birman", "EngSet", "Havane",
         "Pomer ", "Ragdol", "StBern", "Shiba ", "Siames", "Wheate"]

p2_labels = [
    "00_AmBulldog", "01_PitBull*", "02_Beagle", "03_Birman",
    "04_EngSetter", "05_Havanese", "06_Pomeran*", "07_Ragdoll",
    "08_StBern*", "09_ShibaInu", "10_Siamese", "11_Wheaten",
    "12_cat_basic", "13_cat_mask", "14_dog_floppy", "15_dog_spitz"
]

hdr = "               " + " ".join(f"u{u:02d}{'*' if known[u]>=0 else ' '} " for u in range(12))
print("=== PASS 2 RAW LOGITS (* = u2:Pom, u4:StBern, u5:PitBull) ===")
print(hdr)
for i, lab in enumerate(p2_labels):
    row = " ".join(f"{p2[i, u]:+5.2f}" for u in range(12))
    top2 = np.argsort(-p2[i])[:2]
    print(f"{lab:14s} {row} | top: u{top2[0]},u{top2[1]}")

# Softmax probabilities per image
def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

sm2 = softmax(p2)
print("\n=== PASS 2 TOP-3 SOFTMAX PER IMAGE ===")
for i, lab in enumerate(p2_labels):
    order = np.argsort(-sm2[i])
    s = ", ".join(f"u{u}({sm2[i,u]:.2f})" for u in order[:3])
    print(f"  {lab:14s}: {s}")

# Per-unit z-score across the 16 Pass 2 images
p2_z = (p2 - p2.mean(axis=0, keepdims=True)) / (p2.std(axis=0, keepdims=True) + 1e-8)
print("\n=== PASS 2 TOP-4 PREFERRED STIMULI PER UNIT (unit z-score) ===")
for u in range(12):
    order = np.argsort(-p2_z[:, u])
    top = ", ".join(f"{p2_labels[i]}({p2[i,u]:+.2f},z={p2_z[i,u]:+.2f})" for i in order[:4])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: {top}")

# Double-centered (row-centered then col-centered)
p2_rc = p2 - p2.mean(axis=1, keepdims=True)
p2_dc = p2_rc - p2_rc.mean(axis=0, keepdims=True)
print("\n=== PASS 2 TOP-4 DOUBLE-CENTERED INTERACTION PER UNIT ===")
for u in range(12):
    order = np.argsort(-p2_dc[:, u])
    top = ", ".join(f"{p2_labels[i]}({p2_dc[i,u]:+.2f})" for i in order[:4])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: {top}")

# Correlation of units across Pass 1 + Pass 2 combined (32 images)
P = np.vstack([p1, p2])
P_rc = P - P.mean(axis=1, keepdims=True)
corr = np.corrcoef(P_rc.T)
print("\n=== TOP-3 CORRELATED UNITS ACROSS PASS 1+2 (row-centered) ===")
for u in range(12):
    order = np.argsort(-corr[u])
    nns = ", ".join(f"u{v}({corr[u,v]:+.2f})" for v in order if v != u)[:30]
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: {nns}")
