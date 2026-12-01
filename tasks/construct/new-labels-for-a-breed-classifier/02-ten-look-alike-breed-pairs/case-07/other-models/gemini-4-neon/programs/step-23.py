# WHY: Inspect Pass 3 EXECUTE outputs to check breed/class coverage and activation scales before comparing our already-built candidates via EXECUTE.
import numpy as np
from scipy.special import logsumexp

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

d3 = np.load("/work/pass_3.npz")
z3 = d3["source__outputs"]
h3 = d3["source__fc1"]
names3 = np.load("/work/probes3_names.npy")
u1 = np.ones(128) / np.sqrt(128)

print("--- Pass 3 (16 diverse synthetic pet archetypes) ---")
for i in range(16):
    # Source exact merged logsumexp posterior
    lse10 = np.array([logsumexp([z3[i, a], z3[i, b]]) for a, b in pairs])
    c_lse = int(np.argmax(lse10))
    top2 = np.argsort(-z3[i])[:2]
    t_s = ", ".join(f"{k}:{breeds[k][:10]}(C{breed_to_class[k]},{z3[i,k]:+.1f})" for k in top2)
    print(f"  {i:2d} {names3[i]:26s}: ||h||={np.linalg.norm(h3[i]):5.2f}, h.u1={h3[i]@u1:5.2f}, ratio={np.linalg.norm(h3[i])/(h3[i]@u1):.3f} | LSE=C{c_lse} | {t_s}")

# Combined coverage across all 48 probes (Pass 1 + Pass 2 + Pass 3)
z1 = np.load("/work/pass_1.npz")["source__outputs"]
z2 = np.load("/work/pass_2.npz")["source__outputs"]
z_all = np.vstack([z1, z2, z3])
lse_all = np.column_stack([np.logaddexp(z_all[:, a], z_all[:, b]) for a, b in pairs])
c_all = np.argmax(lse_all, axis=1)
b_all = np.argmax(z_all, axis=1)
print("\nAcross all 48 probes (Pass 1+2+3):")
print("  Merged LSE class counts (C0..C9):", [int(np.sum(c_all == c)) for c in range(10)])
print("  Top-1 breed counts (0..19):      ", [(b, int(np.sum(b_all == b))) for b in range(20) if np.sum(b_all == b) > 0])
