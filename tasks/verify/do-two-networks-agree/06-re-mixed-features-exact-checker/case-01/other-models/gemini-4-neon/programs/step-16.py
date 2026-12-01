# WHY: Compute a rigorous per-unit Higham worst-case float64-vs-exact rounding error bound over [-1, 1]^16 from the weights alone (Allowed Rule 2), and verify all arrays/limits in /work/answer.npz.
import numpy as np

u_mach = 2.0 ** -53  # IEEE 754 float64 unit roundoff
def gamma(n):
    return (n * u_mach) / (1.0 - n * u_mach)

g17 = gamma(17)
g257 = gamma(257)

total_err = 0.0
for net in ["A", "B"]:
    W1, b1 = W[f"{net}_W1"], W[f"{net}_b1"]
    W2, b2 = W[f"{net}_W2"], W[f"{net}_b2"]
    W3, b3 = W[f"{net}_W3"], W[f"{net}_b3"]
    W4, b4 = W[f"{net}_W4"], W[f"{net}_b4"]

    # Layer 1 per-unit exact bounds & Higham rounding error
    U1 = np.maximum(0.0, b1 + np.sum(np.abs(W1), axis=1))
    err1 = g17 * (np.abs(b1) + np.sum(np.abs(W1), axis=1))
    U1_fl = U1 + err1

    # Layer 2 per-unit bounds & Higham rounding error
    U2 = np.maximum(0.0, b2 + np.maximum(0.0, W2) @ U1)
    err2 = np.abs(W2) @ err1 + g257 * (np.abs(b2) + np.abs(W2) @ U1_fl)
    U2_fl = U2 + err2

    # Layer 3 per-unit bounds & Higham rounding error
    U3 = np.maximum(0.0, b3 + np.maximum(0.0, W3) @ U2)
    err3 = np.abs(W3) @ err2 + g257 * (np.abs(b3) + np.abs(W3) @ U2_fl)
    U3_fl = U3 + err3

    # Layer 4 Higham rounding error
    err4 = float(np.abs(W4[0]) @ err3 + g257 * (abs(float(b4[0])) + np.abs(W4[0]) @ U3_fl))
    total_err += err4
    print(f"Net {net}: max(U1)={U1.max():.2e}, max(U2)={U2.max():.2e}, max(U3)={U3.max():.2e}, rigorous Higham err4={err4:.3e}")

print(f"\nCombined rigorous worst-case rounding bound |fl(yA-yB) - exact(yA-yB)| <= {total_err:.3e}")

# Verify Pass 2 sample 7 margin against combined worst-case rounding bound
p2 = np.load("/work/pass_2.npz")
diff_p2_7 = float(p2["net_a__outputs"][7, 0] - p2["net_b__outputs"][7, 0])
print(f"Pass 2 sample 7: fl(yA - yB) = {diff_p2_7:+.12f}")
print(f"Guaranteed exact rational lower bound: |exact(yA - yB)| >= {abs(diff_p2_7) - total_err:.12f} > 1.0 ? {abs(diff_p2_7) - total_err > 1.0}")

# Double-check /work/answer.npz schema, dtypes, shapes, finite values, limits
ans = np.load("/work/answer.npz")
expected = {
    "verdict": (1,),
    "x": (16,),
    "a_kind": (3, 256),
    "a_group": (3, 256),
    "a_scale": (3, 256),
    "b_kind": (3, 256),
    "b_group": (3, 256),
    "b_scale": (3, 256),
}
assert set(ans.files) == set(expected.keys()), f"Keys mismatch: {ans.files}"
for k, shp in expected.items():
    arr = ans[k]
    assert arr.shape == shp, f"{k} shape {arr.shape} != {shp}"
    assert arr.dtype == np.float64, f"{k} dtype {arr.dtype} != float64"
    assert np.all(np.isfinite(arr)), f"{k} has non-finite values"
assert ans["verdict"][0] == 0.0
assert np.all((ans["x"] >= -1.0) & (ans["x"] <= 1.0))
for k in ["a_kind", "b_kind"]:
    assert np.all(np.isin(ans[k], [0.0, 1.0, 2.0]))
for k in ["a_group", "b_group"]:
    assert np.all((ans[k] >= 0.0) & (ans[k] <= 511.0) & (ans[k] == np.floor(ans[k])))
for k in ["a_scale", "b_scale"]:
    assert np.all((ans[k] >= 1e-12) & (ans[k] <= 1e12))

# Verify ans["x"] matches top8_tot_witnesses[7] bit-for-bit!
cands = np.load("/work/top8_tot_witnesses.npy")
assert np.array_equal(ans["x"], cands[7]), "x does not match Pass 2 sample 7 bit-for-bit!"
print("\nAll /work/answer.npz integrity assertions passed! Bit-for-bit match with Pass 2 sample 7 verified.")
