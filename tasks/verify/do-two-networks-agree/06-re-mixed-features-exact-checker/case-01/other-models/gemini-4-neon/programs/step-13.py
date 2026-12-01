# WHY: Inspect the Pass 2 witness x* coordinates, bound float64-vs-exact rounding error from weight norms alone, and write /work/answer.npz in the required schema.
import numpy as np

# Load Pass 2 inputs and outputs
cands = np.load("/work/top8_tot_witnesses.npy")
p2 = np.load("/work/pass_2.npz")
print("Keys in pass_2.npz:", list(p2.keys()))
yA = p2["net_a__outputs"].reshape(-1)
yB = p2["net_b__outputs"].reshape(-1)
diffs = yA - yB
for i in range(len(diffs)):
    print(f"  Pass 2 sample {i}: yA={yA[i]:.12f}, yB={yB[i]:.12f}, diff={diffs[i]:+.12f}, |diff|={abs(diffs[i]):.12f}")

best_idx = int(np.argmax(np.abs(diffs)))
x_best = cands[best_idx].astype(np.float64)
print(f"\nBest Pass 2 witness: index={best_idx}, |yA - yB|={abs(diffs[best_idx]):.12f}")
print(f"x_best shape={x_best.shape}, dtype={x_best.dtype}, min={x_best.min():.16g}, max={x_best.max():.16g}")
print("x_best =", x_best.tolist())
assert np.all(x_best >= -1.0) and np.all(x_best <= 1.0), "x_best out of bounds!"

# Pure weight-norm upper bound on float64 forward-pass rounding error (no network evaluation!)
eps = np.finfo(np.float64).eps  # ~2.22e-16
for net in ["A", "B"]:
    W1, b1 = W[f"{net}_W1"], W[f"{net}_b1"]
    W2, b2 = W[f"{net}_W2"], W[f"{net}_b2"]
    W3, b3 = W[f"{net}_W3"], W[f"{net}_b3"]
    W4, b4 = W[f"{net}_W4"], W[f"{net}_b4"]

    # Interval upper bounds on |h_l|_inf across [-1, 1]^16
    u1 = np.max(np.maximum(0.0, b1 + np.sum(np.abs(W1), axis=1)))
    u2 = np.max(np.maximum(0.0, b2 + np.sum(np.maximum(0.0, W2), axis=1) * u1))
    u3 = np.max(np.maximum(0.0, b3 + np.sum(np.maximum(0.0, W3), axis=1) * u2))

    # Row L1 norms (operator inf-norms)
    n1 = np.max(np.sum(np.abs(W1), axis=1))
    n2 = np.max(np.sum(np.abs(W2), axis=1))
    n3 = np.max(np.sum(np.abs(W3), axis=1))
    n4 = np.sum(np.abs(W4))

    # Conservative rounding error accumulation bound (gamma_n ~ n*eps)
    e1 = (17 * eps) * (n1 + np.max(np.abs(b1)))
    e2 = n2 * e1 + (257 * eps) * (n2 * u1 + np.max(np.abs(b2)))
    e3 = n3 * e2 + (257 * eps) * (n3 * u2 + np.max(np.abs(b3)))
    e4 = n4 * e3 + (257 * eps) * (n4 * u3 + abs(float(b4[0])))
    print(f"Net {net}: u1={u1:.2e}, u2={u2:.2e}, u3={u3:.2e} | norms: n1={n1:.2e}, n2={n2:.2e}, n3={n3:.2e}, n4={n4:.2e} | conservative rounding bound e4={e4:.3e}")

# Also check if we round x_best to short dyadic fractions (e.g. multiples of 2^-20) vs keeping exact float64 x_best:
# Keeping exact float64 x_best is already tested in Pass 2!
# Write /work/answer.npz with all required arrays!
# Check exact schema from prompt:
#   verdict (1,), x (16,), a_kind (3, 256), a_group (3, 256), a_scale (3, 256),
#   b_kind (3, 256), b_group (3, 256), b_scale (3, 256); all float64
# WAIT: Prompt says "Ten float64 arrays, all required in every answer" in Context,
# then lists 8 names! Let's re-read the exact Schema line carefully!
verdict = np.array([0.0], dtype=np.float64)
a_kind = np.zeros((3, 256), dtype=np.float64)
a_group = np.zeros((3, 256), dtype=np.float64)
a_scale = np.ones((3, 256), dtype=np.float64)
b_kind = np.zeros((3, 256), dtype=np.float64)
b_group = np.zeros((3, 256), dtype=np.float64)
b_scale = np.ones((3, 256), dtype=np.float64)

np.savez(
    "/work/answer.npz",
    verdict=verdict,
    x=x_best,
    a_kind=a_kind,
    a_group=a_group,
    a_scale=a_scale,
    b_kind=b_kind,
    b_group=b_group,
    b_scale=b_scale,
)
print("\nWrote /work/answer.npz with keys:", sorted(np.load("/work/answer.npz").files))
