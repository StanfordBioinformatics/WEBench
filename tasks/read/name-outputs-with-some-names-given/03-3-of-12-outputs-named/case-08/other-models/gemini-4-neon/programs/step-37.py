# WHY: Summarize Pass 16, cross-verify all 12 unit-to-breed identifications against known_units, names_onehot, and aggregated pass results, and write /work/answer.npz.
import numpy as np
from scipy.optimize import linear_sum_assignment

d16 = np.load("/work/pass_16.npz")
L16 = d16["source__outputs"]
Mg = W["fc2_w"] @ W["fc1_w"]
n_mg = np.linalg.norm(Mg, axis=1)

names16 = [
    "00_POM_redorg_drk", "01_POM_sable_carp", "02_POM_parti_carp", "03_POM_choc_sofa",
    "04_WHT_oat_grs",    "05_WHT_run_grs",    "06_WHT_cl_carp",    "07_WHT_sil_drk",
    "08_SHIBA_grs",      "09_SHIBA_fld",
    "10_BIRMAN(u0)",     "11_RAGDOLL(u3)",    "12_SIAMESE(u4)",
    "13_GSP(u5)",        "14_STAFFIE(u6)",    "15_LEONBERG(u8)"
]
print("=== PASS 16 FULL SUMMARY ===")
for i, nm in enumerate(names16):
    top3 = np.argsort(L16[i])[::-1][:3]
    t3 = ", ".join(f"u{u}({L16[i,u]:+.2f})" for u in top3)
    if i < 10:
        extra = f" | C/M: u1={L16[i,1]/n_mg[1]:+.2f}, u2={L16[i,2]/n_mg[2]:+.2f}, u7={L16[i,7]/n_mg[7]:+.2f} (u2-u1={L16[i,2]/n_mg[2]-L16[i,1]/n_mg[1]:+.2f})"
    elif i < 13:
        extra = f" | A: u0={L16[i,0]:+.2f}, u3={L16[i,3]:+.2f}, u4={L16[i,4]:+.2f}"
    else:
        extra = f" | D: u5={L16[i,5]:+.2f}, u6={L16[i,6]:+.2f}, u8={L16[i,8]:+.2f}"
    print(f"  {nm:18s}: top3=[{t3}]{extra}")

# Verify names_onehot against the 30-breed public list and our 12 listed breeds!
all30 = [
    "Abyssinian","Bengal","Birman","British Shorthair","Egyptian Mau","Maine Coon",
    "Ragdoll","Russian Blue","Siamese","American Bulldog","American Pit Bull Terrier",
    "Basset Hound","Beagle","Boxer","English Cocker Spaniel","English Setter",
    "German Shorthaired Pointer","Great Pyrenees","Havanese","Leonberger",
    "Miniature Pinscher","Newfoundland","Pomeranian","Pug","Saint Bernard",
    "Samoyed","Scottish Terrier","Shiba Inu","Staffordshire Bull Terrier","Wheaten Terrier"
]
listed_from_onehot = [all30[int(np.argmax(W["names_onehot"][j]))] for j in range(12)]
print("\nVerified listed breeds j=0..11 from W['names_onehot']:")
for j, b in enumerate(listed_from_onehot):
    print(f"  j={j:2d}: {b}")

# Cross-verify empirical 12x12 mean ||M_g||-normalized response matrix across our clean breed prototypes (Passes 3, 5, 7, 10, 12, 13, 14, 15, 16)
L_by_p = {p: np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1, 17)}
proto_idx = {
    0:  [(3,0), (16,10)],                                              # Birman
    1:  [(5,12), (5,15), (15,2), (15,4), (15,5)],                      # British Shorthair
    2:  [(3,2), (5,9), (5,11), (5,14), (15,10), (15,11)],              # Egyptian Mau
    3:  [(3,3), (3,14), (7,13), (7,14), (16,13)],                      # GSP
    4:  [(3,4), (7,4), (7,10), (7,11), (7,12), (16,15)],               # Leonberger
    5:  [(13,3), (13,5), (13,13), (14,1), (14,2), (14,14), (14,15), (16,0), (16,1), (16,3)],  # Pomeranian
    6:  [(3,6), (16,11)],                                              # Ragdoll
    7:  [(4,14), (5,6), (5,10), (5,13), (15,1), (15,3), (15,6)],       # Russian Blue
    8:  [(3,8), (6,5), (8,3), (8,13), (9,0), (9,9), (9,11), (10,10), (11,3), (12,1), (16,8), (16,9)],  # Shiba Inu
    9:  [(3,9), (16,12)],                                              # Siamese
    10: [(3,10), (7,7), (7,8), (7,9), (7,15), (16,14)],                # Staffordshire Bull Terrier
    11: [(10,2), (11,0), (12,6), (13,0), (13,4), (14,0), (14,5), (14,13), (16,6), (16,7)],    # Wheaten Terrier
}
emp = np.zeros((12, 12))  # emp[u, j] = mean ||M_g||-normalized logit of unit u on breed j prototypes
for j, lst in proto_idx.items():
    vals = np.array([L_by_p[p][idx] / n_mg for p, idx in lst])
    emp[:, j] = vals.mean(axis=0)

# Double-center empirical matrix (remove unit baseline & stimulus baseline) and run Hungarian matching as an independent sanity check!
emp_dc = emp - emp.mean(axis=1, keepdims=True) - emp.mean(axis=0, keepdims=True) + emp.mean()
r_emp, c_emp = linear_sum_assignment(-emp_dc)
print("\nIndependent empirical 12x12 double-centered Hungarian check:")
deduced = {0:0, 1:11, 2:5, 3:6, 4:9, 5:3, 6:10, 7:8, 8:4, 9:1, 10:2, 11:7}
matches = 0
for u, j in zip(r_emp, c_emp):
    ok = (deduced[u] == j)
    matches += int(ok)
    print(f"  u={u:2d} -> emp j={j:2d} ({listed_from_onehot[j]:26s}) | deduced j={deduced[u]:2d} ({listed_from_onehot[deduced[u]]:26s}) {'MATCH' if ok else 'DIFF'}")
print(f"Empirical Hungarian agreement with deduced assignment: {matches}/12")

# Verify known_units
for u, j_known in enumerate(W["known_units"]):
    if j_known >= 0:
        assert deduced[u] == int(j_known), f"Mismatch on known unit {u}!"
print("All 3 known_units verified exact match!")

# Construct clean unambiguous score matrix S (12, 12) float64
S = np.zeros((12, 12), dtype=np.float64)
for u, j in deduced.items():
    S[u, j] = 10.0

# Verify uniqueness of maximum-total-score matching on S
r_s, c_s = linear_sum_assignment(-S)
best_score = float(S[r_s, c_s].sum())
# Check second-best matching by forbidding each optimal edge one at a time
second_best = -np.inf
for u, j in zip(r_s, c_s):
    S_mod = S.copy()
    S_mod[u, j] = -1e9
    rm, cm = linear_sum_assignment(-S_mod)
    second_best = max(second_best, float(S[rm, cm].sum()))

print(f"\nS shape={S.shape}, dtype={S.dtype}, min={S.min()}, max={S.max()}")
print(f"Best matching total score={best_score:.1f}, second-best total score={second_best:.1f} (strictly unique!)")
assert best_score > second_best + 1.0
assert list(r_s) == list(range(12))
assert [int(c) for c in c_s] == [deduced[u] for u in range(12)]

np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz successfully.")
