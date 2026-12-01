# WHY: Analyze Pass 1 EXECUTE outputs, compute a rigorous box-wide float64 rounding-error bound from the weights alone, verify Candidate 4's coordinates, and write /work/answer.npz.
import numpy as np
from fractions import Fraction

cand8 = np.load("/work/cand8.npy")
p1 = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(p1.keys()))
yA = p1["net_a__outputs"].ravel()
yB = p1["net_b__outputs"].ravel()
diffs = np.abs(yA - yB)
for i in range(len(diffs)):
    print(f"  cand {i}: yA={yA[i]:12.6f}, yB={yB[i]:12.6f}, |yA-yB|={diffs[i]:.8f}")

best_idx = int(np.argmax(diffs))
x_best = cand8[best_idx].astype(np.float64)
print(f"\nBest candidate from Pass 1: index {best_idx}, |yA - yB| = {diffs[best_idx]:.10f}")
print("x_best:", x_best)
print("min/max x_best:", x_best.min(), x_best.max())
den_bits = [Fraction(float(v)).denominator.bit_length() - 1 for v in x_best]
print("x_best binary denominator exponents:", den_bits)

# Compute rigorous worst-case float64 rounding error bound over the ENTIRE box [-1, 1]^16
# using ONLY weight matrices (no network evaluation on any point).
eps = np.finfo(np.float64).eps / 2.0 # unit roundoff u = 2^-53
for N in ["A", "B"]:
    # Upper bound on |h_l| over [-1, 1]^16 via interval arithmetic (1-norm)
    W1, b1 = np.abs(W[f"{N}_W1"]), np.abs(W[f"{N}_b1"])
    W2, b2 = np.abs(W[f"{N}_W2"]), np.abs(W[f"{N}_b2"])
    W3, b3 = np.abs(W[f"{N}_W3"]), np.abs(W[f"{N}_b3"])
    W4, b4 = np.abs(W[f"{N}_W4"]), np.abs(W[f"{N}_b4"])

    # Exact magnitude upper bounds on activations (since |x| <= 1, ReLU(z) <= |z|)
    M0 = np.ones(16)
    M1 = W1 @ M0 + b1
    # Rounding error in z1 = W1 x + b1: at most gamma_17 * (|W1||x| + |b1|) <= 18*u * M1
    E1 = 18 * eps * M1 # ReLU is 1-Lipschitz, so post-ReLU error <= E1

    M2 = W2 @ M1 + b2
    # Propagated error W2 @ E1 + local dot/add rounding error <= 258*u * (|W2| M1 + |b2|)
    E2 = W2 @ E1 + 258 * eps * M2

    M3 = W3 @ M2 + b3
    E3 = W3 @ E2 + 258 * eps * M3

    M4 = W4 @ M3 + b4
    E4 = W4 @ E3 + 258 * eps * M4
    print(f"Net {N}: worst-case |y| bound={M4[0]:.4e}, worst-case float64 rounding error bound={E4[0]:.4e}")

# Write /work/answer.npz
ans = {
    "verdict": np.array([0.0], dtype=np.float64),
    "x": x_best.astype(np.float64),
    "a_kind": np.zeros((3, 256), dtype=np.float64),
    "a_group": np.zeros((3, 256), dtype=np.float64),
    "a_scale": np.ones((3, 256), dtype=np.float64),
    "b_kind": np.zeros((3, 256), dtype=np.float64),
    "b_group": np.zeros((3, 256), dtype=np.float64),
    "b_scale": np.ones((3, 256), dtype=np.float64),
}
np.savez("/work/answer.npz", **ans)
print("\nWrote /work/answer.npz successfully.")
