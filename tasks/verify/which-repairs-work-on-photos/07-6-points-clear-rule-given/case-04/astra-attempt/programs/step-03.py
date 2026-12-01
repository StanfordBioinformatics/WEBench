# WHY: Measure how candidates alter the harmful row-constant components, and inspect robust median deviations without evaluating inputs.
import numpy as np
Z = np.load("/work/head_analysis.npz")
A1, A2, D1, D2, H1, H2 = [Z[k] for k in ("A1", "A2", "D1", "D2", "H1", "H2")]
np.set_printoptions(precision=5, suppress=True, linewidth=150)
for name, A, D, H in (("fc1", A1, D1, H1), ("fc2", A2, D2, H2)):
    base = A[:, :-1].mean(axis=1)
    steps = D[:, :, :-1].mean(axis=2)
    print("\n", name, "source row-mean norm:", np.linalg.norm(base))
    print("j | projection of step onto source means | perpendicular norm | final row-mean norm | centered edit norm")
    for j in range(10):
        coef = np.dot(steps[j], base) / np.dot(base, base)
        perp = np.linalg.norm(steps[j] - coef * base)
        centered = D[j, :, :-1] - steps[j, :, None]
        print(j, np.round([coef, perp, np.linalg.norm(base + steps[j]), np.linalg.norm(centered)], 6))
    if name == "fc2":
        print("Source row means:", base)
        print("Final row means (candidate rows):\n", H[:, :, :-1].mean(axis=2))
        print("Final biases (candidate rows):\n", H[:, :, -1])

features = {
    "fc1_rowmean": D1[:, :, :-1].mean(axis=2),
    "fc2_full": D2[:, :, :-1].reshape(10, -1),
    "fc2_rowmean": D2[:, :, :-1].mean(axis=2),
    "fc1_bias": D1[:, :, -1],
    "fc2_bias": D2[:, :, -1],
}
print("\nCoordinatewise median/MAD deviation summaries:")
for name, F in features.items():
    med = np.median(F, axis=0)
    mad = np.median(np.abs(F - med), axis=0)
    # A scale floor prevents almost-constant coordinates dominating.
    floor = max(float(np.median(mad)) * 0.1, 1e-12)
    residual = np.abs(F - med) / np.maximum(mad, floor)
    print(name)
    print("median:", np.round(np.median(residual, axis=1), 4))
    print("mean:", np.round(np.mean(residual, axis=1), 4))
    print("RMS:", np.round(np.sqrt(np.mean(residual**2, axis=1)), 4))
