# WHY: Construct the analytic posterior-moment affine normalizer; preserve all
# classifier layers. No network outputs or activations are computed.
import numpy as np
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
T = np.load("/work/calibration_posterior.npz")
C, P = M["C"], D["P"]
Abar, Vbar, Vmean = T["Abar"], T["Vbar"], T["Vmean"]
# For a fresh case, Cov(x,x')=C E[A]^T and
# Cov(x')=E[A C A^T]+Cov(A mu+beta).
# This gives the minimum-variance affine estimate of the original centered reading.
B = np.linalg.solve(Vbar+Vmean, Abar@C).T
answer = {
    "mu": np.asarray(T["centerbar"], dtype=np.float64),
    "P": np.asarray(P@B, dtype=np.float64),
}
for name in ["W1","b1","W2","b2","W3","b3"]:
    answer[name] = np.array(D[name], dtype=np.float64, copy=True)
expected = {"mu":(12,), "P":(12,12), "W1":(32,12), "b1":(32,),
            "W2":(64,32), "b2":(64,), "W3":(8,64), "b3":(8,)}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name])) <= 1e6
for name in ["W1","b1","W2","b2","W3","b3"]:
    assert np.array_equal(answer[name],D[name])
np.savez("/work/answer.npz", **answer)

# Calibration uncertainty diagnostics, computed entirely from moments.
cross=P@C@Abar.T
residual=np.eye(12)-cross@np.linalg.solve(Vbar+Vmean,cross.T)
residual=(residual+residual.T)/2
print("Saved /work/answer.npz")
print("Normalizer singular values",np.linalg.svd(answer["P"],compute_uv=False))
print("Posterior normalized-reading residual covariance eigenvalues",
      np.linalg.eigvalsh(residual))
print("Posterior normalized-reading total residual variance",np.trace(residual))
print("Classifier layers unchanged:",True)
print("Maximum absolute submitted entry",
      max(float(np.max(np.abs(v))) for v in answer.values()))
