# WHY: Verify Pass 12 12x12 validation matching via Hungarian algorithm, construct /work/answer.npz, and verify unique optimal matching and schema compliance
import numpy as np
from scipy.optimize import linear_sum_assignment

p12 = np.load("/work/pass_12.npz")["source__outputs"]  # (16, 12)
known = W['known_units'].astype(int)
breeds = [
    "0:AmBulldog", "1:PitBull*", "2:Beagle", "3:Birman",
    "4:EngSetter", "5:Havanese", "6:Pomeran*", "7:Ragdoll",
    "8:StBernard*", "9:ShibaInu", "10:Siamese", "11:Wheaten"
]

# Expected unit -> breed assignment
u_to_b = {
    0: 9,   # Shiba Inu
    1: 7,   # Ragdoll
    2: 6,   # Pomeranian (KNOWN)
    3: 3,   # Birman
    4: 8,   # Saint Bernard (KNOWN)
    5: 1,   # American Pit Bull Terrier (KNOWN)
    6: 11,  # Wheaten Terrier
    7: 10,  # Siamese
    8: 0,   # American Bulldog
    9: 4,   # English Setter
    10: 5,  # Havanese
    11: 2,  # Beagle
}

# Verify known_units match
for u, j in enumerate(known):
    if j >= 0:
        assert u_to_b[u] == j, f"Mismatch on known unit {u}: {u_to_b[u]} != {j}"
assert set(u_to_b.values()) == set(range(12)), "Not a bijection!"

print("=== PASS 12 UNIFIED 12-BREED VALIDATION (rows=breeds 0..11, cols=units 0..11) ===")
hdr = "               " + " ".join(f"u{u:02d}  " for u in range(12))
print(hdr)
for b in range(12):
    row = " ".join(f"{p12[b, u]:+5.2f}" for u in range(12))
    tu = int(np.argmax(p12[b]))
    exp_u = [u for u, bb in u_to_b.items() if bb == b][0]
    mark = "OK" if tu == exp_u else f"(exp u{exp_u}={p12[b, exp_u]:+.2f})"
    print(f"{breeds[b]:14s} {row} | top:u{tu:02d} {mark}")

print("\nExtra 4 cross-checks (12:PitBull*, 13:AmBulldog_R, 14:EngSetter_sit, 15:Siamese_grs):")
x_labs = ["12:PitBull*", "13:AmBull_R", "14:EngSet_s", "15:Siam_grs"]
x_exp = [5, 8, 9, 7]
for k, (lab, eu) in enumerate(zip(x_labs, x_exp)):
    row = " ".join(f"{p12[12+k, u]:+5.2f}" for u in range(12))
    tu = int(np.argmax(p12[12+k]))
    print(f"{lab:14s} {row} | top:u{tu:02d} (exp u{eu:02d}={p12[12+k, eu]:+.2f})")

# Check Hungarian matching on Pass 12[0:12] raw logits AND softmax!
# Note: M[u, b] = logit/softmax of unit u on breed b
M_logit = p12[:12].T  # (12 units, 12 breeds)
e = np.exp(p12[:12] - p12[:12].max(axis=1, keepdims=True))
sm = e / e.sum(axis=1, keepdims=True)
M_sm = sm.T           # (12 units, 12 breeds)

for name, M in [("Pass12 Raw Logits", M_logit), ("Pass12 Softmax", M_sm)]:
    r_ind, c_ind = linear_sum_assignment(-M)
    matches = sum(1 for u, b in zip(r_ind, c_ind) if u_to_b[u] == b)
    print(f"\nHungarian matching on {name}: {matches}/12 agree with deduced assignment!")
    for u, b in zip(r_ind, c_ind):
        ok = "MATCH" if u_to_b[u] == b else f"DIFF(deduced={u_to_b[u]})"
        print(f"  u{u:2d} -> {breeds[b]:14s} (score={M[u,b]:+.4f}) [{ok}]")

# Build clean permutation score matrix S (12, 12) float64 with strict unique maximum
S = np.zeros((12, 12), dtype=np.float64)
for u, b in u_to_b.items():
    S[u, b] = 1.0

# Verify S with Hungarian algorithm and check strict uniqueness (second-best matching)
r_opt, c_opt = linear_sum_assignment(-S)
opt_score = S[r_opt, c_opt].sum()
# Check second best by forbidding each optimal edge one at a time
second_best = -1e18
for u, b in zip(r_opt, c_opt):
    S_mod = S.copy()
    S_mod[u, b] = -1e9
    r2, c2 = linear_sum_assignment(-S_mod)
    second_best = max(second_best, S[r2, c2].sum())

print(f"\nAnswer matrix S: shape={S.shape}, dtype={S.dtype}, finite={np.isfinite(S).all()}, max_abs={np.abs(S).max()}")
print(f"Optimal total score = {opt_score:.1f}, second-best total score = {second_best:.1f}, gap = {opt_score - second_best:.1f}")
assert opt_score == 12.0 and second_best == 10.0

np.savez("/work/answer.npz", S=S)
# Verify saved npz keys
z = np.load("/work/answer.npz")
assert list(z.keys()) == ["S"]
assert z["S"].shape == (12, 12) and z["S"].dtype == np.float64
print("Successfully wrote and verified /work/answer.npz!")
